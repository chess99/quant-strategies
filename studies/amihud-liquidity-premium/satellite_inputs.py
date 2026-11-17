"""资本实验只读输入装配/来源绑定；不运行账户或计算收益。"""

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pandas as pd


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "src"))
from quant_research.data.store import ResearchDataStore, sha256_file
from quant_research.paths import data_path
from quant_research.result_export import input_summary, public_metadata


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec); sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


MATRIX = load("satellite_input_matrix", HERE / "run_matrix.py")
ETF = load("satellite_input_etf", ROOT / "studies/factor-research/run_strategy_accounts.py")
DATASETS = ("price_liquidity_panel", "corporate_actions", "security_master", "daily_market_state")
REVIEWS = (ROOT / "studies/factor-research/inputs/amihud-action-audit.json",
    ROOT / "studies/factor-research/inputs/amihud-execution-action-review.json",
    HERE / "strict-control-action-review.json", HERE / "additional-cash-action-review.json",
    HERE / "strict-old-history-scope-review.json", HERE / "compensation-share-credit-review.json",
    ROOT / "studies/personal-active-quant/inputs/h1-review.json",
    ROOT / "studies/personal-active-quant/inputs/h1-original-action-review.json",
    ROOT / "studies/personal-active-quant/inputs/h1-lifecycle-review.json",
    ROOT / "studies/factor-research/inputs/gross-reorganization-review.json",
    MATRIX.RUNNER.ACTION_AUDIT.READINESS)
ETFS = {"SH510300", "SH510500", "SH511010", "SH518880"}
LEGACY_ETF_STATE = dict(policy="legacy-absent-paused-default-false",symbols=sorted(ETFS),
    condition="only when the accepted four-ETF table has no paused column",
    preserved="explicit paused values, buy/sell blocks, stock unknown states and SH512100 halt states")


def legacy_etf_execution_state(bars):
    """先恢复原ETF缺列语义，再合并股票；不填充显式未知状态。"""
    frame=bars.copy()
    if "paused" not in frame:
        frame["paused"]=False
    return frame


def canonical_digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                    separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def request_snapshot(cache, stock_symbols):
    """只定位固定公开dividend请求；输出聚合版本，不导出个人缓存清单。"""
    initial = json.loads((ROOT / "studies/personal-active-quant/inputs/h1-review.json").read_text())["symbols"]
    additions = json.loads(MATRIX.RUNNER.ACTION_AUDIT.READINESS.read_text())["dividend_request_scope"]["minimum_issuers"]
    scope = sorted(set(initial + additions + [symbol[2:]+"."+symbol[:2] for symbol in stock_symbols]))
    rows, found = [], 0
    for code in scope:
        request = dict(api_name="dividend", params={"ts_code": code}, fields="")
        key = hashlib.sha256(json.dumps(request, sort_keys=True).encode()).hexdigest()
        path = Path(cache) / (key + ".json")
        digest = sha256_file(path) if path.is_file() else None
        found += int(digest is not None)
        rows.append((code, digest))
    return dict(dataset="fixed-public-stock-dividend-request-history", version=canonical_digest(rows),
        symbol_count=len(scope), existing_request_count=found, missing_request_count=len(scope)-found,
        credential_files_read=False, private_cache_inventory_exported=False)


def smallcap_binding(directory=None):
    directory = Path(directory or ROOT/"data/quant-research/experiments/amihud-satellite/512100-inputs")
    summary = json.loads((directory/"summary.json").read_text())
    review = HERE/"smallcap-etf-source-review.json"
    if (summary.get("confirmation_ready") is not True or summary.get("computed_returns") is not False
            or summary.get("first_common_session") != "2017-01-03"
            or sha256_file(review) != summary["source_review_sha256"]):
        raise ValueError("smallcap ETF official input is not accepted at the fixed common start")
    artifacts = {}
    for name in ("bars","actions","calendar"):
        item = summary["artifacts"][name]
        digest = sha256_file(directory/item["path"])
        if digest != item["sha256"]:
            raise ValueError("smallcap ETF accepted artifact changed: "+name)
        artifacts[name] = digest
    return dict(symbol="SH512100",listing_date="2016-11-04",common_start="2017-01-03",
        source_review_sha256=sha256_file(review),summary_sha256=sha256_file(directory/"summary.json"),
        artifacts_sha256=artifacts,computed_returns=False)


def bind_metadata(store=None, benchmark=None, *, stock_symbols=None, verify_files=True, include_smallcap=False):
    store = ResearchDataStore(store)
    benchmark = Path(benchmark or data_path("quant-research/experiments/factor-research/benchmark-inputs"))
    summaries, manifests = [], {}
    for name in DATASETS:
        manifest = store.read_manifest(name)
        if verify_files:
            for item in manifest["data_files"]:
                if sha256_file(store.root / item["path"]) != item["sha256"]:
                    raise ValueError("declared stock data file fingerprint differs: " + name)
        digest = sha256_file(store.manifest_path(name))
        manifests[name] = digest
        summaries.append(input_summary(name, dict(manifest, version=digest)))
    if stock_symbols is None:
        # 只读身份列取得原信号全集，不计算信号或市场收益。
        symbols = set()
        for item in store.read_manifest("price_liquidity_panel")["data_files"]:
            symbols.update(pd.read_parquet(store.root / item["path"], columns=["symbol"]).symbol)
        stock_symbols = sorted(symbols)
    dividend = request_snapshot(MATRIX.RUNNER.ACTION_AUDIT.DEFAULT_CACHE, stock_symbols)
    summary = json.loads((benchmark / "summary.json").read_text())
    if summary.get("confirmation_ready") is not True or set(summary["symbols"]) != ETFS:
        raise ValueError("the four existing ETF benchmark inputs are not accepted")
    artifacts = {}
    for name in ("bars", "actions", "calendar"):
        artifact = summary["artifacts"][name]
        path = benchmark / artifact["path"]
        digest = sha256_file(path)
        if digest != artifact["sha256"]:
            raise ValueError("accepted ETF artifact fingerprint differs: " + name)
        artifacts[name] = digest
    qlib = data_path("qlib/cn_data")
    result = dict(status="read-only-input-binding", computed_returns=False, investment_accounts_run=0,
        stock_inputs=summaries, stock_input_manifest_sha256=manifests,
        public_dividend_history=dividend,
        reviewed_source_sha256={path.relative_to(ROOT).as_posix(): sha256_file(path) for path in REVIEWS},
        qlib_source_sha256=sha256_file(qlib / "source-manifest.json"),
        source_calendar_sha256=sha256_file(qlib / "calendars/day.txt"),
        etf_benchmark_summary_sha256=sha256_file(benchmark / "summary.json"),
        etf_artifact_sha256=artifacts, etf_symbols=sorted(ETFS), period=summary["period"],
        etf_execution_state_adapter=dict(LEGACY_ETF_STATE),
        stock_data_files_verified=bool(verify_files),
        actual_path_entitlement_audit_still_required=True)
    if include_smallcap:
        result["smallcap_style_input"] = smallcap_binding()
    return result


def prepare(store=None, benchmark=None, *, include_smallcap=False):
    """装配一套原股票信号市场及共同报价；调用时仍不执行任何投资账户。"""
    benchmark = Path(benchmark or data_path("quant-research/experiments/factor-research/benchmark-inputs"))
    MATRIX._initialize(store, MATRIX.RUNNER.ACTION_AUDIT.DEFAULT_CACHE,
        ROOT / "studies/factor-research/inputs/amihud-action-audit.json", None,
        [HERE / "strict-control-action-review.json", HERE / "additional-cash-action-review.json"],
        HERE / "strict-old-history-scope-review.json", HERE / "compensation-share-credit-review.json", "floor-reserve20")
    stock = MATRIX._INPUTS
    summary = json.loads((benchmark / "summary.json").read_text())
    if summary.get("confirmation_ready") is not True:
        raise ValueError("ETF source inputs are not accepted")
    bars = pd.read_parquet(ETF.artifact(benchmark, summary, "bars"))
    actions = ETF.etf_actions(pd.read_parquet(ETF.artifact(benchmark, summary, "actions")))
    if set(bars.symbol) != ETFS or set(actions.symbol).difference(ETFS):
        raise ValueError("ETF input identity differs from the fixed four-asset scope")
    if set(stock.bars.symbol) & ETFS:
        raise ValueError("stock and ETF raw quotes overlap")
    bars = legacy_etf_execution_state(bars)
    if include_smallcap:
        smallcap_binding()
        directory = ROOT/"data/quant-research/experiments/amihud-satellite/512100-inputs"
        extra_bars,extra_actions = pd.read_parquet(directory/"bars.parquet"),pd.read_parquet(directory/"actions.parquet")
        if set(extra_bars.symbol) != {"SH512100"} or extra_bars.trade_date.lt("2016-11-04").any():
            raise ValueError("smallcap ETF input is outside its legal listed history")
        bars = pd.concat([bars,extra_bars],ignore_index=True)
        actions = pd.concat([actions,extra_actions],ignore_index=True)
    combined = pd.concat([stock.bars, bars], ignore_index=True)
    if combined.duplicated(["symbol", "trade_date"]).any():
        raise ValueError("duplicate combined execution quote")
    binding = bind_metadata(store, benchmark, stock_symbols=stock.market.symbols,include_smallcap=include_smallcap)
    raw_cache = MATRIX.RUNNER.DEFAULT_OUTPUT.parent/"raw-execution-bars.parquet"
    binding["materialized_stock_raw_quotes"] = dict(dataset="stock-raw-execution-quotes",
        version=sha256_file(raw_cache),source_signature_sha256=sha256_file(raw_cache.with_suffix(".json")),
        accepted_row_count=stock.metadata["raw_bar_rows"],empty_quote_placeholders_removed=stock.metadata["empty_quote_placeholders_removed"])
    return SimpleNamespace(stock=stock, bars=combined,
        actions=pd.concat([stock.actions, actions], ignore_index=True),
        calendar=stock.calendar, full_calendar=stock.market.calendar, binding=binding)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--store", type=Path)
    parser.add_argument("--benchmark", type=Path)
    parser.add_argument("--output", type=Path, default=ROOT / "data/quant-research/experiments/amihud-satellite/input-binding.json")
    args = parser.parse_args()
    result = bind_metadata(args.store, args.benchmark)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(public_metadata(result, repo_root=ROOT), ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(dict(status=result["status"], computed_returns=False, stock_data_files_verified=result["stock_data_files_verified"])))
