"""准备本机 A 股研究数据并检查离线可用性。"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from quant_research.data.store import ResearchDataStore, sha256_file  # noqa: E402
from quant_research.data.local_setup import (  # noqa: E402
    download,
    fetch_json,
    prepare_qlib,
    prepare_foundation,
    ingest_reference_csv,
    prepare_industry,
    prepare_valuation,
    prepare_corporate_actions,
    prepare_events,
)
from quant_research.data.market_sync import build_market_state_partitions  # noqa: E402
from quant_research.data.research_panel import build_local_panel  # noqa: E402
from quant_research.paths import data_home, data_path  # noqa: E402


INITIAL_DOLT_REF = "mchh8lnag4hfd51hnvkceqrc1341t9an"
REQUIRED = (
    "security_master",
    "trading_calendar",
    "daily_valuation",
    "daily_turnover",
    "industry_membership",
    "corporate_actions",
    "daily_market_state",
    "price_liquidity_panel",
    "benchmark_total_return",
    "fundamentals_pit",
)


DAILY_DATASETS = {
    "security_master",
    "trading_calendar",
    "daily_valuation",
    "daily_market_state",
    "price_liquidity_panel",
    "benchmark_total_return",
}


def qlib_readiness(root):
    import pandas as pd

    problems = []
    end = None
    symbols = []
    try:
        calendar = pd.DatetimeIndex(
            pd.to_datetime((root / "calendars/day.txt").read_text().splitlines(), errors="raise")
        )
        if calendar.empty or calendar.has_duplicates or not calendar.is_monotonic_increasing:
            problems.append("invalid_calendar")
        else:
            end = str(calendar[-1].date())
        symbols = [
            line.split()[0] for line in (root / "instruments/all.txt").read_text().splitlines()
        ]
        if not symbols:
            problems.append("empty_instruments")
        for symbol in symbols:
            for field in ("open", "high", "low", "close", "volume", "amount", "factor"):
                path = root / "features" / symbol.lower() / f"{field}.day.bin"
                if not path.is_file() or path.stat().st_size < 8 or path.stat().st_size % 4:
                    problems.append(f"missing_or_invalid_feature:{symbol}:{field}")
    except (OSError, ValueError, IndexError) as exc:
        problems.append(str(exc))
    return {
        "ready": not problems,
        "end_date": end,
        "symbols": len(symbols),
        "problem_count": len(problems),
        "problems": problems[:5],
    }


def readiness(store, *, verify_hashes=False):
    datasets = {}
    qlib = qlib_readiness(data_path("qlib/cn_data"))
    for name in REQUIRED:
        path = store.manifest_path(name)
        problems, bad_files = [], []
        try:
            manifest = json.loads(path.read_text())
            artifacts = manifest["data_files"]
            if not artifacts or int(manifest["row_count"]) <= 0:
                problems.append("empty_dataset")
            observed_rows = 0
            for artifact in artifacts:
                target = Path(artifact["path"])
                if not target.is_absolute():
                    target = store.root / target
                if not target.is_file():
                    bad_files.append(str(target))
                    continue
                if target.stat().st_size != artifact["bytes"]:
                    bad_files.append(str(target))
                    continue
                if verify_hashes:
                    if sha256_file(target) != artifact["sha256"]:
                        bad_files.append(str(target))
                        continue
                    import pyarrow.parquet as pq

                    observed_rows += pq.read_metadata(target).num_rows
            if bad_files:
                problems.append("missing_or_damaged_files")
            if verify_hashes and observed_rows != manifest["row_count"]:
                problems.append("row_count_mismatch")
            checks = manifest.get("checks", {})
            for key, value in checks.items():
                if key.endswith("_passed") and value is False:
                    problems.append(f"failed_check:{key}")
            if name in DAILY_DATASETS and qlib["end_date"]:
                if (manifest.get("date_range") or {}).get("end") != qlib["end_date"]:
                    problems.append("stale_date_range")
            datasets[name] = {
                "ready": not problems,
                "rows": manifest["row_count"],
                "date_range": manifest.get("date_range"),
                "quality": manifest["quality_grade"],
                "file_count": len(artifacts),
                "manifest_sha256": sha256_file(path),
                "problems": problems,
                "damaged_file_count": len(bad_files),
                "damaged_files": bad_files[:5],
                "source_non_success_count": len(manifest.get("failures", [])),
                "source_failures": manifest.get("coverage", {}).get("failed_symbols", 0),
                "coverage": {
                    k: v
                    for k, v in manifest.get("coverage", {}).items()
                    if k not in {"field_coverage", "by_year"}
                },
            }
        except (OSError, ValueError, KeyError, TypeError) as exc:
            datasets[name] = {"ready": False, "problems": [str(exc)]}
    return {
        "scope": "A股日频价量、历史状态、基本面与本地账户研究",
        "data_home": str(data_home()),
        "qlib_ready": qlib["ready"],
        "qlib": qlib,
        "verification": "normalized_sha256_and_parquet_rows"
        if verify_hashes
        else "files_sizes_dates_coverage",
        "local_research_ready": qlib["ready"] and all(x["ready"] for x in datasets.values()),
        "datasets": datasets,
        "fundamentals_preloaded": datasets["fundamentals_pit"]["ready"],
    }


def references(store, ref=INITIAL_DOLT_REF):
    folder = data_home() / "downloads/dolthub" / ref
    definitions = [
        ("ts_a_stock_list.csv", "security_master"),
        ("final_a_stock_limit.csv", "daily_price_limit"),
        ("bao_a_stock_eod_info.csv", "daily_turnover"),
    ]
    for filename, dataset in definitions:
        target = folder / filename
        expected = None
        if target.exists() and store.manifest_path(dataset).exists():
            sources = store.read_manifest(dataset).get("source_files", [])
            candidates = [a for a in sources if Path(a["path"]).name == filename]
            if candidates:
                expected = candidates[-1]["sha256"]
        url = f"https://www.dolthub.com/csv/chenditc/investment_data/{ref}/{filename.removesuffix('.csv')}"
        download(url, target, sha256=expected)
    return folder


def benchmark(store, refresh=False):
    import pandas as pd
    from quant_research.data.contracts import DatasetManifest, QualityGrade

    root = data_home() / "downloads/csindex/H00905"
    root.mkdir(parents=True, exist_ok=True)
    end = pd.to_datetime(data_path("qlib/cn_data/calendars/day.txt").read_text().splitlines())[-1]
    rows = []
    sources = []
    for year in range(2014, end.year + 1):
        path = root / f"{year}.json"
        if not path.exists() or (refresh and year == end.year):
            payload = fetch_json(
                "https://www.csindex.com.cn/csindex-home/perf/index-perf",
                params={
                    "indexCode": "H00905",
                    "startDate": f"{year}0101",
                    "endDate": f"{year}1231" if year < end.year else end.strftime("%Y%m%d"),
                },
            )
            if not payload.get("data"):
                raise ValueError(f"benchmark missing: {year}")
            path.write_text(json.dumps(payload, ensure_ascii=False))
        payload = json.loads(path.read_text())
        rows.extend(payload.get("data") or [])
        sources.append(
            {"path": str(path), "bytes": path.stat().st_size, "sha256": sha256_file(path)}
        )
    frame = pd.DataFrame(rows)
    frame["trade_date"] = pd.to_datetime(frame.tradeDate, format="%Y%m%d")
    frame["symbol"] = "H00905"
    frame["close"] = pd.to_numeric(frame.close)
    calendar = pd.to_datetime(data_path("qlib/cn_data/calendars/day.txt").read_text().splitlines())
    before = len(frame)
    frame = (
        frame[frame.trade_date.isin(calendar)]
        .drop_duplicates("trade_date")
        .sort_values("trade_date")
    )
    frame = frame[["symbol", "trade_date", "close"]]
    artifact = store.write_parquet("benchmark_total_return", frame)
    manifest = DatasetManifest(
        schema_version=1,
        dataset="benchmark_total_return",
        provider="csindex/CSI500-total-return",
        quality_grade=QualityGrade.B,
        row_count=len(frame),
        columns=list(frame.columns),
        data_files=[artifact],
        source_files=sources,
        date_range={
            "start": str(frame.trade_date.min().date()),
            "end": str(frame.trade_date.max().date()),
        },
        notes=["按交易日历剔除接口额外返回的非交易日区间锚点。"],
        checks={"nontrading_anchor_rows_removed": before - len(frame)},
    )
    store.write_manifest(manifest)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--stage",
        choices=[
            "all",
            "qlib",
            "references",
            "foundation",
            "normalize-references",
            "industry",
            "valuation",
            "financial",
            "corporate",
            "events",
            "state",
            "features",
            "benchmark",
            "check",
        ],
        default="all",
    )
    parser.add_argument("--release", default="2026-10-23")
    parser.add_argument("--update", action="store_true")
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument(
        "--verify-hashes", action="store_true", help="检查全部标准化文件SHA-256与Parquet行数"
    )
    args = parser.parse_args(argv)
    if args.workers < 1:
        parser.error("--workers must be positive")
    if args.offline and args.update:
        parser.error("--offline and --update cannot be combined")
    store = ResearchDataStore()
    if args.offline:
        os.environ["QUANT_RESEARCH_OFFLINE"] = "1"
        report = readiness(store, verify_hashes=args.verify_hashes)
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return 0 if report["local_research_ready"] else 2
    stages = (
        [
            "qlib",
            "references",
            "foundation",
            "normalize-references",
            "industry",
            "valuation",
            "financial",
            "corporate",
            "events",
            "state",
            "benchmark",
            "features",
        ]
        if args.stage == "all"
        else [args.stage]
    )
    for stage in stages:
        print("DATA_STAGE", stage, flush=True)
        if stage == "qlib":
            prepare_qlib("latest" if args.update else args.release)
        elif stage == "references":
            references(store)
        elif stage == "foundation":
            from quant_research.data.security_lifecycle import (
                sync_security_lifecycle_snapshot,
                load_latest_security_lifecycle_snapshot,
            )

            if args.update:
                sync_security_lifecycle_snapshot(store)
            else:
                try:
                    load_latest_security_lifecycle_snapshot(store)
                except FileNotFoundError:
                    sync_security_lifecycle_snapshot(store)
            prepare_foundation(
                store, data_home() / "downloads/dolthub" / INITIAL_DOLT_REF / "ts_a_stock_list.csv"
            )
        elif stage == "normalize-references":
            folder = data_home() / "downloads/dolthub" / INITIAL_DOLT_REF
            if args.update or not store.manifest_path("daily_price_limit").exists():
                ingest_reference_csv(store, folder / "final_a_stock_limit.csv", "limits")
            if args.update or not store.manifest_path("daily_turnover").exists():
                ingest_reference_csv(store, folder / "bao_a_stock_eod_info.csv", "bao")
        elif stage == "industry":
            prepare_industry(store, refresh=args.update)
        elif stage == "valuation":
            prepare_valuation(store, workers=args.workers, refresh=args.update)
        elif stage == "financial":
            from quant_research.data.financial_statements import (
                EastmoneyFinancialStatementProvider,
                sync_financial_statement_partitions,
            )

            sync_financial_statement_partitions(
                store,
                store.read_parquet("security_master"),
                provider=EastmoneyFinancialStatementProvider(retries=2, timeout=25),
                workers=args.workers,
                refresh=args.update,
            )
        elif stage == "corporate":
            prepare_corporate_actions(store, refresh=args.update)
        elif stage == "events":
            prepare_events(store)
        elif stage == "state":
            state_path = store.manifest_path("daily_market_state")
            source_end = data_path("qlib/cn_data/calendars/day.txt").read_text().splitlines()[-1]
            current_end = (
                store.read_manifest("daily_market_state").get("date_range", {}).get("end")
                if state_path.exists()
                else None
            )
            build_market_state_partitions(
                store,
                qlib_root=data_path("qlib/cn_data"),
                resume=not args.update and current_end == source_end,
            )
        elif stage == "features":
            build_local_panel(store)
        elif stage == "benchmark":
            benchmark(store, refresh=args.update)
    report = readiness(store, verify_hashes=args.verify_hashes)
    store.write_json_report("local_research_readiness", report)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    outputs = {
        "foundation": ("security_master", "trading_calendar"),
        "normalize-references": ("daily_turnover",),
        "industry": ("industry_membership",),
        "valuation": ("daily_valuation",),
        "financial": ("fundamentals_pit",),
        "corporate": ("corporate_actions",),
        "state": ("daily_market_state",),
        "features": ("price_liquidity_panel",),
        "benchmark": ("benchmark_total_return",),
    }
    if args.stage in ("all", "check"):
        passed = report["local_research_ready"]
    elif args.stage == "qlib":
        passed = report["qlib_ready"]
    else:
        passed = all(report["datasets"][name]["ready"] for name in outputs.get(args.stage, ()))
    return 0 if passed else 2


if __name__ == "__main__":
    raise SystemExit(main())
