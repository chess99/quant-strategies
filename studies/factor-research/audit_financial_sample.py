"""固定输入样本的财务快照复验；不计算标签、IC、组合或账户收益。"""

import argparse
import hashlib
import json
from pathlib import Path
import sys

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from quant_research.data.store import ResearchDataStore, sha256_file
from quant_research.factors.financial import build_financial_snapshots
from quant_research.factors.input_cache import load_cached_income
from quant_research.factors.experiment import load_experiment
from quant_research.paths import data_path


SYMBOLS = ("SH600000", "SH600519", "SZ000001", "SZ000564", "SH600157", "SZ002157",
           "SZ300750", "SH688005")


def run(cache, output, summary_path):
    experiment = load_experiment(Path(__file__).with_name("evaluation-contract.json"))
    contract = experiment.contract
    track = next(item for item in contract["data_tracks"] if item["id"] == "income-historical-csi800")
    calendar_path = data_path("qlib/cn_data/calendars/day.txt")
    dates = pd.DatetimeIndex(pd.to_datetime(calendar_path.read_text().splitlines()))
    timing = contract["timing"]
    anchor = dates.get_loc(pd.Timestamp(timing["observation_anchor"]))
    observed = dates[anchor::timing["primary_observation_stride_sessions"]]
    observed = observed[(observed >= track["feature_start"]) & (observed <= track["end"])]
    income = load_cached_income(cache, symbols=SYMBOLS,
        start=pd.Timestamp(track["requested_history_start"]).strftime("%Y%m%d"),
        end=pd.Timestamp(track["end"]).strftime("%Y%m%d"))
    if not income.audit["request_scope_complete"]:
        raise ValueError("fixed financial sample request coverage is incomplete")
    store = ResearchDataStore()
    manifest = store.read_manifest("daily_valuation")
    files = {item["path"]: item for item in manifest["data_files"]}
    caps, verified = [], []
    for symbol in SYMBOLS:
        relative = "normalized/daily_valuation/symbol=" + symbol + "/data.parquet"
        item = files[relative]
        if sha256_file(store.root / relative) != item["sha256"]:
            raise ValueError("valuation input differs from accepted source manifest")
        frame = pd.read_parquet(store.root / relative, columns=["symbol", "trade_date", "market_cap"])
        frame = frame[frame.trade_date.isin(observed)].copy()
        frame = frame.rename(columns={"trade_date": "observation_date", "market_cap": "total_market_cap"})
        frame["available_at"] = frame.observation_date.dt.tz_localize("Asia/Shanghai") + pd.Timedelta(hours=16)
        frame["source_ref"] = "daily_valuation:dated-close-observable-batch-B"
        caps.append(frame)
        verified.append(dict(symbol=symbol, sha256=item["sha256"], exact_date_rows=len(frame)))
    snapshots = build_financial_snapshots(income.records, observed, SYMBOLS,
        pd.concat(caps, ignore_index=True), disclosure_barriers=income.disclosure_barriers)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    for name, frame in (("values", snapshots.values), ("status", snapshots.status),
                        ("available-at", snapshots.available_at)):
        frame.to_parquet(output / (name + ".parquet"))
    snapshots.lineage.to_parquet(output / "lineage.parquet", index=False)
    snapshots.periods.to_parquet(output / "periods.parquet")
    current = snapshots.lineage[snapshots.lineage.component.eq("current")].copy()
    complete_ttm = snapshots.status.drop(columns="total_market_cap").eq("ok").all(axis=1)
    current_keys = pd.MultiIndex.from_frame(current[["symbol", "observation_date"]])
    current["ttm_fields_ok"] = complete_ttm.reindex(current_keys).to_numpy()
    age = {}
    for scope, selected in (("all_selected_current_reports", current),
                             ("complete_ttm_fields", current[current.ttm_fields_ok])):
        age[scope] = {}
        for name, field in (("report_age_days", "report_period"),
                            ("publication_age_days", "selected_public_date")):
            values = (selected.observation_date - pd.to_datetime(selected[field])).dt.days.dropna()
            age[scope][name] = dict(available=len(values), median=None if values.empty else float(values.median()),
                                    maximum=None if values.empty else float(values.max()))
    summary = dict(kind="fixed-input-pilot-no-labels-IC-or-strategy-returns",
        selection="Fixed eight prior quote/unit audit symbols, including financial-sector and corporate-action cases; not an investment universe or a coverage estimate for all stocks.",
        symbols=list(SYMBOLS), observations=len(observed), income=income.audit,
        evaluation_contract_sha256=experiment.contract_sha256,
        observation_grid=dict(calendar_sha256=sha256_file(calendar_path),
            dates_sha256=hashlib.sha256("\n".join(observed.strftime("%Y-%m-%d")).encode()).hexdigest(),
            start=observed[0].date().isoformat(), end=observed[-1].date().isoformat(),
            count=len(observed), anchor=timing["observation_anchor"],
            stride_sessions=timing["primary_observation_stride_sessions"]),
        financial=snapshots.audit, age=age, valuation_files=verified,
        age_scope="All-selected includes unsupported company types and incomplete TTM; complete_ttm_fields requires all six TTM fields ok and does not impose a market-cap or trading-universe filter.",
        valuation_manifest_sha256=sha256_file(store.manifest_path("daily_valuation")),
        valuation_timing="Dated public close-observable batch at16:00; source grade B, not independent vintage timestamp certification.",
        source={"kind": "local-reference", "files": [
            "studies/factor-research/audit_financial_sample.py",
            "src/quant_research/factors/input_cache.py",
            "src/quant_research/factors/financial.py"]})
    summary_path = Path(summary_path)
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path,
        default=data_path("quant-research/experiments/personal-active-quant/h1-tushare"))
    parser.add_argument("--output", type=Path,
        default=data_path("quant-research/experiments/factor-research/financial-pilot"))
    parser.add_argument("--summary", type=Path,
        default=data_path("quant-research/experiments/factor-research/financial-pilot/summary.json"))
    args = parser.parse_args()
    summary = run(args.cache, args.output, args.summary)
    print(json.dumps(dict(symbols=len(summary["symbols"]), observations=summary["observations"],
        rows=summary["financial"]["requested_grid_rows"],
        field_status_counts=summary["financial"]["field_status_counts"], age=summary["age"]), ensure_ascii=False))


if __name__ == "__main__":
    main()
