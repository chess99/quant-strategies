"""首批16因子的离线输入物化；不计算IC、模型、组合或账户收益。

逐证券分别保存因子长表、5/20/60日标签、观察日上下文及私有财务溯源。
历史CSI800输入范围不代表全A价格轨道；未知、非成员及CDR均保留原请求网格。
"""

import argparse
from collections import Counter, defaultdict
from functools import lru_cache
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from quant_research.data.index_membership import read_qlib_index_membership
from quant_research.data.security_master import normalize_symbol
from quant_research.data.store import ResearchDataStore, sha256_file
from quant_research.factors.experiment import load_experiment
from quant_research.factors.features import compute_symbol_factors
from quant_research.factors.financial import build_financial_snapshots
from quant_research.factors.input_cache import load_cached_income
from quant_research.factors.labels import ORDINARY_INVESTOR_SCOPE, build_forward_labels
from quant_research.factors.market import read_symbol_market
from quant_research.factors.total_return import build_total_return
from quant_research.paths import data_path


HERE = Path(__file__).resolve().parent
TIMEZONE = "Asia/Shanghai"
PRICE_OPERATORS = frozenset({"volatility", "cumulative_return", "amihud"})
SOURCE_FILES = (
    "studies/factor-research/build_initial_panel.py", "studies/factor-research/build_gross_inputs.py",
    "studies/factor-research/run_development.py", "src/quant_research/factors/market.py",
    "src/quant_research/factors/total_return.py", "src/quant_research/factors/features.py",
    "src/quant_research/factors/financial.py", "src/quant_research/factors/input_cache.py",
    "src/quant_research/factors/labels.py", "src/quant_research/factors/action_projection.py",
    "src/quant_research/factors/experiment.py", "src/quant_research/factors/catalog.py",
    "src/quant_research/data/index_membership.py", "src/quant_research/data/security_master.py",
    "src/quant_research/data/research_panel.py", "src/quant_research/data/store.py",
    "src/quant_research/factors/validation.py", "src/quant_research/paths.py",
)


@lru_cache(maxsize=None)
def _study(name):
    spec = importlib.util.spec_from_file_location("initial_panel_" + name, HERE / (name + ".py"))
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


def _write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(_study("build_gross_inputs")._plain(value),
        ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def _symbol(value):
    text = str(value).strip().upper()
    return normalize_symbol(text[7:] + text[:6] if text[6:7] == "." else text)


def _definition(value):
    return value.as_dict() if hasattr(value, "as_dict") else dict(value)


def observation_dates(calendar, contract):
    dates = pd.DatetimeIndex(calendar)
    timing = contract["timing"]
    track = next(row for row in contract["data_tracks"] if row["id"] == "common-combination")
    anchor = dates.get_loc(pd.Timestamp(timing["observation_anchor"]))
    selected = dates[anchor::timing["primary_observation_stride_sessions"]]
    selected = selected[(selected >= track["feature_start"]) & (selected <= track["end"])]
    if selected.empty:
        raise ValueError("registered observation grid is empty")
    return selected


def required_start(calendar, observed, definitions):
    dates = pd.DatetimeIndex(calendar)
    window = max(_definition(item).get("parameters", {}).get("window", 1) for item in definitions)
    position = dates.get_loc(observed[0]) - window
    if position < 0:
        raise ValueError("calendar cannot supply the full registered warmup")
    return dates[position]


def validate_input_scope(income_audit, gross_summary, needed_start, end):
    if income_audit.get("request_scope_complete") is not True:
        raise ValueError("explicit income request scope must be complete before materialization")
    if set(income_audit.get("requested_report_types", [])) != {"1", "4", "5"}:
        raise ValueError("initial panel requires explicitly complete report types1/4/5")
    period = gross_summary["period"]
    if pd.Timestamp(period["start"]) > needed_start or pd.Timestamp(period["end"]) < end:
        raise ValueError("gross action period does not cover the actual trading-session warmup/end")


def instrument_scope(symbol, stock_symbols, historical_symbols):
    """历史股票指数范围加券主表身份模型；不按当前存续、年龄或大小准入。"""
    if symbol.startswith("SH689"):
        return "cdr"
    if symbol in stock_symbols and symbol in historical_symbols:
        return "ordinary_a_share"
    return "unrecognized_instrument_scope"


def materialize_symbol(symbol, market, observed, calendar, definitions, *, income_records,
                       barriers, events, instrument_scope, members, as_of):
    """单证券纯计算；不把标签、行业或未来成员资格传入因子构造。"""
    definitions = [_definition(item) for item in definitions]
    if len(definitions) != 16 or len({item["id"] for item in definitions}) != 16:
        raise ValueError("initial panel requires the complete16-factor grid")
    observed = pd.DatetimeIndex(observed)
    dates = pd.DatetimeIndex(calendar)
    members = np.asarray(members, dtype=bool)
    if len(members) != len(observed):
        raise ValueError("historical membership differs from observation grid")
    ordinary = instrument_scope == "ordinary_a_share"
    quotes = market.bars.copy()
    context = market.context.copy()
    if (not quotes.symbol.eq(symbol).all() or not context.symbol.eq(symbol).all()
            or quotes.trade_date.duplicated().any() or context.observation_date.duplicated().any()):
        raise ValueError("market input security/date identity mismatch")
    context = context.set_index("observation_date").reindex(observed)
    context["symbol"] = symbol
    caps = context[["symbol", "total_market_cap"]].rename_axis("observation_date").reset_index()
    caps["available_at"] = caps.observation_date.dt.tz_localize(TIMEZONE) + pd.Timedelta(hours=16)
    caps["source_ref"] = "daily_valuation:dated-close-observable-batch-B"
    financial = build_financial_snapshots(income_records, observed, [symbol], caps,
                                          disclosure_barriers=barriers)
    financial_frame = financial.for_symbol(symbol)
    base = quotes.merge(market.context[["observation_date", "turnover", "turnover_available_at"]],
        left_on="trade_date", right_on="observation_date", how="left", validate="one_to_one")
    ordinary_defs, price_defs, turnover_defs = [], [], []
    for item in definitions:
        operator = item["implementation"]
        operator = operator["operator"] if isinstance(operator, dict) else operator
        if operator in PRICE_OPERATORS:
            price_defs.append(item)
        elif item.get("parameters", {}).get("field") == "turnover":
            turnover_defs.append(item)
        else:
            ordinary_defs.append(item)
    groups = [compute_symbol_factors(base, dates, ordinary_defs, observations=observed,
                                     financial=financial_frame).to_long_frame()]
    turnover_bars = base.copy()
    turnover_bars["available_at"] = turnover_bars.turnover_available_at
    groups.append(compute_symbol_factors(turnover_bars, dates, turnover_defs,
                                        observations=observed).to_long_frame())
    if ordinary:
        # 首个原价可从除权后收盘seed；额外保留前一日历键验证登记日，不补其价格。
        first = max(0, dates.get_loc(quotes.trade_date.min()) - 1)
        price_dates = dates[first:dates.get_loc(quotes.trade_date.max()) + 1]
        tri = build_total_return(quotes, price_dates, actions=events["actions"],
            unresolved=events["unresolved"], lifecycle=events["lifecycle"])
        price = base.merge(tri.frame[["trade_date", "total_return_close", "available_at"]]
            .rename(columns={"available_at": "tri_available_at"}),
            on="trade_date", how="left", validate="one_to_one")
        # 仅价格组依赖经济行动时点；成交额及换手组继续使用原日线批次。
        combined = [max(raw, total) if pd.notna(raw) and pd.notna(total) else pd.NaT
                    for raw, total in zip(price.available_at, price.tri_available_at)]
        price["available_at"] = pd.to_datetime(combined, utc=True).tz_convert(TIMEZONE)
        tri_at_observation = tri.frame.set_index("trade_date").reindex(observed)
        context["tri_segment_id"] = tri_at_observation.segment_id
        context["tri_status"] = tri_at_observation.status
        context["tri_reason_codes"] = tri_at_observation.reason_codes
        tri_audit = tri.source_audit
    else:
        price = base.copy()
        price["total_return_close"] = np.nan
        context["tri_segment_id"] = pd.array([pd.NA]*len(context), dtype="Int64")
        context["tri_status"] = "unsupported_instrument_units"
        context["tri_reason_codes"] = [("unsupported_instrument_units",)]*len(context)
        tri_audit = dict(status="unsupported_instrument_units", computed_total_return_index=False)
    groups.append(compute_symbol_factors(price, dates, price_defs, observations=observed).to_long_frame())
    features = pd.concat(groups, ignore_index=True).rename(columns={"status": "feature_status"})
    order = {item["id"]: index for index, item in enumerate(definitions)}
    features["factor_version"] = features.factor_id.map({item["id"]: item["version"] for item in definitions})
    features = features.assign(_order=features.factor_id.map(order)).sort_values(
        ["forecast_date", "_order"]).drop(columns="_order").reset_index(drop=True)
    label_quotes = quotes.rename(columns={"raw_open": "open"})
    if not ordinary:
        label_quotes = label_quotes.copy()
        label_quotes["open"] = np.nan  # 不先计算普通单位财富再把结果隐藏。
    labels = build_forward_labels(label_quotes, dates, observed, [symbol], horizons=(5, 20, 60),
        actions=events["actions"] if ordinary else [],
        lifecycle_events=events["lifecycle"] if ordinary else [], as_of=as_of,
        investor_scope=ORDINARY_INVESTOR_SCOPE)
    if ordinary:
        labels = _study("build_gross_inputs").gate_unresolved_labels(labels, events["unresolved"])
    else:
        features["value"] = np.nan
        features["available_at"] = pd.Series(pd.NaT, index=features.index,
                                              dtype="datetime64[ns, Asia/Shanghai]")
        features["feature_status"] = "unsupported_instrument_units"
        labels["status"] = "blocked"
        labels["reason_codes"] = [("unsupported_instrument_units",)]*len(labels)
        for field in ("gross_return", "ending_shares", "gross_cash_entitlement", "locked_shares_at_exit",
                      "unknown_availability_shares"):
            labels[field] = np.nan
        labels["exit_tradability"] = "not_evaluated"
    features["feature_eligible"] = (features.feature_status.eq("ok") & np.isfinite(features.value)
        & pd.to_datetime(features.available_at, utc=True).le(pd.to_datetime(features.decision_at, utc=True)))
    context = context.rename_axis("forecast_date").reset_index()
    context["industry"] = context.industry_code
    context["decision_at"] = context.forecast_date.dt.tz_localize(TIMEZONE) + pd.Timedelta(days=1)
    context["instrument_scope"] = instrument_scope
    context["ordinary_a_share"] = ordinary
    context["historical_member"] = members
    context["cohort_eligible"] = members & ordinary
    common = features.groupby("forecast_date").feature_eligible.agg(["all", "size"])
    context["common16_feature_eligible"] = context.forecast_date.map(common["all"] & common["size"].eq(16))
    if (len(features) != 16*len(observed) or len(labels) != 3*len(observed)
            or features.duplicated(["symbol", "forecast_date", "factor_id"]).any()
            or labels.duplicated(["symbol", "forecast_date", "horizon"]).any()
            or not set(features.forecast_date) == set(observed)
            or not set(labels.forecast_date) == set(observed)):
        raise ValueError("materialized symbol lost a requested grid cell")
    arithmetic = _study("run_development").verify_label_sample(labels,
        events["actions"] if ordinary else [], bars=quotes)
    return dict(features=features, labels=labels, context=context, financial=financial_frame,
        financial_lineage=financial.lineage,
        audit=dict(symbol=symbol, instrument_scope=instrument_scope, market=market.source_audit,
            total_return=tri_audit, financial=financial.audit, arithmetic=arithmetic))


def write_partition(output, symbol, panel):
    output = Path(output)
    directory = output / "partitions" / ("symbol=" + symbol)
    directory.mkdir(parents=True, exist_ok=True)
    artifacts = {}
    for name in ("features", "labels", "context", "financial", "financial_lineage"):
        frame = panel[name].copy()
        if name == "financial_lineage":
            # 全缺失证券的空字典也须保留，避免Parquet空struct不可写或跨分区推断不一。
            for field in ("field_statuses", "field_values"):
                frame[field] = frame[field].map(lambda value: json.dumps(
                    _study("build_gross_inputs")._plain(value), sort_keys=True, allow_nan=False))
        path = directory / (name.replace("_", "-") + ".parquet")
        frame.to_parquet(path, index=False)
        artifacts[name] = dict(path=path.relative_to(output).as_posix(), sha256=sha256_file(path), rows=len(frame))
    path = directory / "source-audit.json"
    _write_json(path, panel["audit"])
    artifacts["source_audit"] = dict(path=path.relative_to(output).as_posix(), sha256=sha256_file(path))
    return dict(symbol=symbol, artifacts=artifacts)


def _gross_bundle(directory, calendar_sha256, symbols_sha256):
    directory = Path(directory)
    summary = json.loads((directory / "summary.json").read_text())
    for name, fingerprint in summary["artifacts_sha256"].items():
        if sha256_file(directory / (name + ".json")) != fingerprint:
            raise ValueError("gross input artifact differs from its accepted summary")
    for name, fingerprint in summary["generation_source_sha256"].items():
        if sha256_file(ROOT / name) != fingerprint:
            raise ValueError("gross generation source changed; rebuild inputs")
    if summary["selection_sha256"] != sha256_file(HERE / "inputs/gross-action-selection.json"):
        raise ValueError("gross source selection changed")
    for kind, path in _study("build_gross_inputs").REVIEW_PATHS.items():
        if summary["provenance"]["review_sha256"][kind] != sha256_file(path):
            raise ValueError("gross source review changed")
    if (summary["provenance"]["calendar_sha256"] != calendar_sha256
            or summary["provenance"]["symbols_sha256"] != symbols_sha256):
        raise ValueError("gross calendar or requested security scope changed")
    return summary, {name: json.loads((directory / (name + ".json")).read_text())
                     for name in ("actions", "unresolved", "lifecycle")}


def _master(store):
    frames = []
    for item in store.read_manifest("security_master")["data_files"]:
        relative = Path(item["path"])
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError("unsafe security master source path")
        path = store.root / relative
        if not path.is_file() or sha256_file(path) != item["sha256"]:
            raise ValueError("security master source differs from declared manifest")
        frames.append(pd.read_parquet(path))
    return pd.concat(frames, ignore_index=True)


def materialize(output, gross_dir, *, cache=None, store=None, qlib_root=None, symbols=None):
    """完整请求先过财务1/4/5及权益预热覆盖门，再逐证券物化；不自动读结果。"""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    start_time = time.monotonic()
    progress = dict(status="checking-input-scope", computed_ic=False, computed_models=False,
                    computed_strategy_returns=False, outer_test_metrics_released=False, symbols_done=0)
    _write_json(output / "progress.json", progress)
    _write_json(output / "summary.json", progress)
    experiment = load_experiment(HERE / "evaluation-contract.json")
    contract, definitions = experiment.contract, experiment.factors
    track = next(row for row in contract["data_tracks"] if row["id"] == "common-combination")
    income_track = next(row for row in contract["data_tracks"] if row["id"] == "income-historical-csi800")
    qlib_root = Path(qlib_root) if qlib_root is not None else data_path("qlib/cn_data")
    calendar_file = qlib_root / "calendars/day.txt"
    calendar = pd.DatetimeIndex(pd.to_datetime(calendar_file.read_text().splitlines()))
    observed = observation_dates(calendar, contract)
    needed = required_start(calendar, observed, definitions)
    end = pd.Timestamp(track["end"])
    symbol_file = ROOT / "studies/personal-active-quant/inputs/h1-review.json"
    registered = sorted(_symbol(item) for item in json.loads(symbol_file.read_text())["symbols"])
    requested = registered if symbols is None else sorted(_symbol(item) for item in symbols)
    if not requested or len(requested) != len(set(requested)) or set(requested).difference(registered):
        raise ValueError("explicit securities must be unique within the registered source scope")
    calendar_hash, symbol_hash = sha256_file(calendar_file), sha256_file(symbol_file)
    gross_summary, gross = _gross_bundle(gross_dir, calendar_hash, symbol_hash)
    income = load_cached_income(cache or data_path("quant-research/experiments/personal-active-quant/h1-tushare"),
        symbols=requested, start=pd.Timestamp(income_track["requested_history_start"]).strftime("%Y%m%d"),
        end=end.strftime("%Y%m%d"), report_types=("1", "4", "5"))
    validate_input_scope(income.audit, gross_summary, needed, end)
    store = store if store is not None else ResearchDataStore()
    for name, fingerprint in gross_summary.get("provenance", {}).get("source_manifest_sha256", {}).items():
        if sha256_file(store.manifest_path(name)) != fingerprint:
            raise ValueError("gross source dataset manifest changed; rebuild inputs")
    master = _master(store)
    stocks = set(master.loc[master.asset_type.eq("stock"), "symbol"].map(_symbol))
    membership_files = {index: qlib_root / "instruments" / filename for index, filename in
                        (("SH000300", "csi300.txt"), ("SH000905", "csi500.txt"))}
    membership = pd.concat([read_qlib_index_membership(index, path)
                           for index, path in membership_files.items()], ignore_index=True)
    historical_symbols = set(membership.symbol)
    universes = {day: set(membership.loc[membership.start_date.le(day) & membership.end_date.ge(day), "symbol"])
                 for day in observed}
    if symbols is None and any(universe.difference(requested) for universe in universes.values()):
        raise ValueError("historical member lies outside the explicitly requested full input scope")
    records, barriers = defaultdict(list), defaultdict(list)
    for row in income.records:
        records[_symbol(row["ts_code"])].append(row)
    for row in income.disclosure_barriers:
        barriers[_symbol(row.get("ts_code", row.get("symbol")))].append(row)
    grouped = {name: defaultdict(list) for name in gross}
    for name, rows in gross.items():
        for row in rows:
            grouped[name][_symbol(row["symbol"])].append(row)
    source_hashes = {name: sha256_file(ROOT / name) for name in SOURCE_FILES}
    manifest_hashes = {name: sha256_file(store.manifest_path(name))
        for name in ("security_master", "daily_valuation", "daily_turnover", "daily_market_state", "industry_membership")
        if store.manifest_path(name).is_file()}
    versions = dict(source_sha256=source_hashes, income_input_version=income.audit["input_version"],
        evaluation_contract_sha256=experiment.contract_sha256, calendar_sha256=calendar_hash,
        symbols_sha256=symbol_hash, gross_summary_sha256=sha256_file(Path(gross_dir) / "summary.json"),
        observed_dates_sha256=hashlib.sha256("\n".join(observed.strftime("%Y-%m-%d")).encode()).hexdigest(),
        membership_sha256={index: sha256_file(path) for index, path in membership_files.items()},
        dataset_manifest_sha256=manifest_hashes)
    run_signature = hashlib.sha256(json.dumps(versions, sort_keys=True).encode()).hexdigest()
    counters = {name: {item.id: Counter() for item in definitions} for name in ("all_requested", "historical_ordinary_a")}
    labels_count = {horizon: Counter() for horizon in (5, 20, 60)}
    cohort_count, scope_count, arithmetic = Counter(), Counter(), Counter()
    partitions = []
    for number, symbol in enumerate(requested, 1):
        progress.update(status="materializing", symbol=symbol, symbols_done=number-1,
            symbols_requested=len(requested), run_signature=run_signature,
            elapsed_seconds=time.monotonic()-start_time)
        _write_json(output / "progress.json", progress)
        market = read_symbol_market(symbol, store=store, qlib_root=qlib_root, calendar=calendar,
                                    start=needed, end=end)
        scope = instrument_scope(symbol, stocks, historical_symbols)
        panel = materialize_symbol(symbol, market, observed, calendar, definitions,
            income_records=records[symbol], barriers=barriers[symbol],
            events={name: table[symbol] for name, table in grouped.items()}, instrument_scope=scope,
            members=[symbol in universes[day] for day in observed], as_of=contract["timing"]["data_as_of"])
        partitions.append(write_partition(output, symbol, panel))
        features, context, labels = panel["features"], panel["context"], panel["labels"]
        eligible_dates = set(context.loc[context.cohort_eligible, "forecast_date"])
        for cohort, frame in (("all_requested", features),
                              ("historical_ordinary_a", features[features.forecast_date.isin(eligible_dates)])):
            for factor, group in frame.groupby("factor_id", sort=False):
                counters[cohort][factor].update(group.feature_status)
        for horizon, frame in labels.groupby("horizon"):
            labels_count[horizon].update(frame.status)
        cohort_count.update(all_requested_rows=len(context), historical_member_rows=int(context.historical_member.sum()),
            ordinary_member_rows=int(context.cohort_eligible.sum()),
            common16_ordinary_member_rows=int((context.cohort_eligible & context.common16_feature_eligible).sum()))
        scope_count[scope] += 1
        arithmetic.update({key: panel["audit"]["arithmetic"][key] for key in ("verified_rows", "action_rows")})
        progress.update(symbols_done=number, elapsed_seconds=time.monotonic()-start_time)
        _write_json(output / "progress.json", progress)
        print(json.dumps(dict(symbol=symbol, symbols_done=number, symbols_requested=len(requested))), flush=True)
    if any(sha256_file(ROOT / name) != fingerprint for name, fingerprint in source_hashes.items()):
        raise ValueError("materialization source changed during run; rerun with a frozen version")
    if any(sha256_file(store.manifest_path(name)) != fingerprint for name, fingerprint in manifest_hashes.items()):
        raise ValueError("dataset manifest changed during materialization")
    summary = dict(status="complete-input-materialization-pending-independent-acceptance", run_signature=run_signature,
        requested_scope="registered-historical800-inputs" if symbols is None else "explicit-source-subset",
        requested_symbols=len(requested), observations=len(observed), factors=contract["catalog"]["factor_ids"],
        horizons=[5, 20, 60], feature_rows=len(requested)*len(observed)*16,
        label_rows=len(requested)*len(observed)*3, context_rows=len(requested)*len(observed),
        observation_grid=dict(first=observed[0], last=observed[-1], anchor=contract["timing"]["observation_anchor"],
            stride_sessions=contract["timing"]["primary_observation_stride_sessions"], needed_warmup_start=needed, source_end=end),
        feature_status_counts=counters, label_status_counts=labels_count,
        cohort_coverage=cohort_count, instrument_scope_counts=scope_count,
        label_arithmetic=arithmetic, income=income.audit, versions=versions, partitions=partitions,
        computed_ic=False, computed_models=False, computed_strategy_returns=False, outer_test_metrics_released=False,
        source=dict(kind="local-reference", files=list(SOURCE_FILES)),
        limitations=["Historical800 input cohort is not full-A price-wide coverage.",
            "Date-observable grade-B market batches and supplied income/action versions are not exhaustive historical-vintage certification.",
            "TRI uses gross dividend reinvestment; forward unit labels do not reinvest and do not prove tradable liquidation.",
            "Financial lineage dictionary columns are JSON strings in private Parquet partitions.",
            "Coverage and arithmetic alone do not authorize inspection of held-back outer-test statistics."])
    _write_json(output / "summary.json", summary)
    progress.update(status="complete-input-materialization", elapsed_seconds=time.monotonic()-start_time)
    _write_json(output / "progress.json", progress)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path,
        default=data_path("quant-research/experiments/factor-research/initial-panel"))
    parser.add_argument("--gross-dir", type=Path,
        default=data_path("quant-research/experiments/factor-research/gross-prewarmup"))
    parser.add_argument("--cache", type=Path,
        default=data_path("quant-research/experiments/personal-active-quant/h1-tushare"))
    parser.add_argument("--symbols", nargs="+", help="仅限定输入验收子集；默认完整1403请求范围")
    args = parser.parse_args()
    summary = materialize(args.output, args.gross_dir, cache=args.cache, symbols=args.symbols)
    print(json.dumps({key: summary[key] for key in ("status", "requested_symbols", "observations",
                                                   "feature_rows", "label_rows", "computed_ic")}))


if __name__ == "__main__":
    main()
