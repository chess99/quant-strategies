"""本机公开研究数据：下载校验、基础表、历史状态与公司行动。"""

from __future__ import annotations

import http.client
import json
import os
import shutil
import socket
import ssl
import tarfile
import threading
import time
from dataclasses import replace
from pathlib import Path

import certifi
import pandas as pd
import requests

from .calendar import build_trading_calendar
from .contracts import DatasetManifest, QualityGrade
from .industry import import_shenwan_history
from .market_reference import (
    normalize_dolthub_baostock_status,
    normalize_dolthub_price_limits,
)
from .security_master import build_security_master, validate_security_master
from .store import sha256_file
from .valuation import EASTMONEY_COLUMN_MAP, sync_valuation_partitions
from ..paths import data_home, data_path


def require_network():
    if os.environ.get("QUANT_RESEARCH_OFFLINE") == "1":
        raise RuntimeError("offline mode forbids data downloads")


def fetch_json(url, *, params=None, timeout=30):
    require_network()
    response = requests.get(url, params=params, timeout=timeout)
    response.raise_for_status()
    return response.json()


def download(url, target, *, sha256=None, expected_size=None):
    """同目录临时文件、有限重试；只在完整下载和校验后替换。"""
    target = Path(target)
    if target.is_file() and (expected_size is None or target.stat().st_size == expected_size):
        if sha256 is not None and sha256_file(target) == sha256.removeprefix("sha256:"):
            return target
        receipt = target.with_suffix(target.suffix + ".receipt.json")
        if sha256 is None and receipt.is_file():
            record = json.loads(receipt.read_text())
            if record["sha256"] == sha256_file(target):
                return target
    require_network()
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(target.suffix + ".part")
    last = None
    for attempt in range(3):
        try:
            offset = temporary.stat().st_size if temporary.exists() else 0
            headers = {"Range": f"bytes={offset}-"} if offset else {}
            with requests.get(url, headers=headers, stream=True, timeout=(20, 60)) as response:
                response.raise_for_status()
                mode = "ab" if offset and response.status_code == 206 else "wb"
                with temporary.open(mode) as handle:
                    for chunk in response.iter_content(1024 * 1024):
                        if chunk:
                            handle.write(chunk)
            if expected_size is not None and temporary.stat().st_size != expected_size:
                raise ValueError("download size mismatch")
            digest = sha256_file(temporary)
            if sha256 is not None and digest != sha256.removeprefix("sha256:"):
                temporary.unlink()
                raise ValueError("download SHA-256 mismatch")
            temporary.replace(target)
            target.with_suffix(target.suffix + ".receipt.json").write_text(
                json.dumps(
                    {
                        "url": url,
                        "bytes": target.stat().st_size,
                        "sha256": digest,
                    },
                    indent=2,
                )
                + "\n"
            )
            return target
        except Exception as exc:
            last = exc
            if attempt < 2:
                time.sleep(attempt + 1)
    raise RuntimeError(f"download failed: {url}: {last}")


def check_archive(archive, manifest):
    if Path(archive).stat().st_size != manifest["archive_size_bytes"]:
        raise ValueError("archive size mismatch")
    if sha256_file(Path(archive)) != manifest["archive_sha256"].removeprefix("sha256:"):
        raise ValueError("archive SHA-256 mismatch")


def install_qlib_archive(archive, target, *, validate_digest=True):
    archive, target = Path(archive), Path(target)
    manifest_path = archive.with_name("qlib_bin.manifest.json")
    manifest = json.loads(manifest_path.read_text()) if manifest_path.is_file() else None
    if validate_digest:
        if manifest is None:
            raise ValueError("archive provenance manifest is required")
        check_archive(archive, manifest)
    if (target / "source-manifest.json").is_file() and manifest is not None:
        if json.loads((target / "source-manifest.json").read_text()) == manifest:
            return
    staging = target.with_name(target.name + ".staging")
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir(parents=True)
    try:
        with tarfile.open(archive) as handle:
            members = []
            for item in handle.getmembers():
                parts = Path(item.name).parts
                if (
                    not parts
                    or parts[0] != "qlib_bin"
                    or ".." in parts
                    or item.issym()
                    or item.islnk()
                    or item.name.startswith("/")
                ):
                    raise ValueError(f"Unsafe archive member: {item.name}")
                if len(parts) == 1:
                    continue
                item.name = str(Path(*parts[1:]))
                members.append(item)
            handle.extractall(staging, members=members, filter="data")
        for name in ("calendars/day.txt", "instruments/all.txt"):
            if not (staging / name).is_file():
                raise ValueError(f"missing {name}")
        dates = pd.to_datetime((staging / "calendars/day.txt").read_text().splitlines())
        if dates.has_duplicates or not dates.is_monotonic_increasing:
            raise ValueError("invalid trading calendar")
        if manifest is not None and str(dates[-1].date()) != manifest["target_trade_date"]:
            raise ValueError("archive date does not match manifest")
        if manifest is not None:
            (staging / "source-manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        if target.exists():
            if any(target.iterdir()):
                old = (
                    json.loads((target / "source-manifest.json").read_text())
                    if (target / "source-manifest.json").exists()
                    else {}
                )
                backup = target.parent / "snapshots" / old.get("release_tag", "unversioned")
                if backup.exists():
                    raise ValueError("existing snapshot requires a new destination")
                backup.parent.mkdir(exist_ok=True)
                target.rename(backup)
            else:
                target.rmdir()
        staging.rename(target)
    finally:
        if staging.exists():
            shutil.rmtree(staging)


def prepare_qlib(release="latest"):
    if release == "latest":
        metadata = fetch_json(
            "https://api.github.com/repos/chenditc/investment_data/releases/latest"
        )
        release = metadata["tag_name"]
    else:
        metadata = fetch_json(
            "https://api.github.com/repos/chenditc/investment_data/releases/tags/" + release
        )
    folder = data_home() / "downloads/qlib" / release
    assets = {a["name"]: a for a in metadata["assets"]}
    for name in ("qlib_bin.manifest.json", "qlib_bin.tar.gz"):
        asset = assets[name]
        download(
            asset["browser_download_url"],
            folder / name,
            sha256=asset.get("digest"),
            expected_size=asset["size"],
        )
    install_qlib_archive(folder / "qlib_bin.tar.gz", data_path("qlib/cn_data"))
    return release


def prepare_foundation(store, stock_list):
    master, manifest = build_security_master(data_path("qlib/cn_data/instruments/all.txt"), store)
    listed = pd.read_csv(stock_list, dtype=str)
    listed["symbol"] = listed.ts_code.str[-2:] + listed.symbol
    listed = listed[listed.symbol.str.match(r"^(SH|SZ|BJ)\d{6}$")].set_index("symbol")
    for index, row in master.iterrows():
        if row.symbol in listed.index:
            ipo = pd.to_datetime(listed.loc[row.symbol, "list_date"])
            if ipo <= row.end_date:
                master.loc[index, "listing_date"] = ipo
                master.loc[index, "lifecycle_source"] = "dolthub/ts_a_stock_list + qlib"
                master.loc[index, "lifecycle_quality"] = "B"
    from .security_lifecycle import (
        load_latest_security_lifecycle_snapshot,
        enrich_security_lifecycle,
    )

    snapshot = None
    try:
        snapshot = load_latest_security_lifecycle_snapshot(store)
        master = enrich_security_lifecycle(master, snapshot)
        manifest = replace(manifest, source_files=manifest.source_files + snapshot.source_files)
    except FileNotFoundError:
        pass
    source_end = master.end_date.max()
    master.loc[master.active_at_source_end, "end_date"] = source_end
    validate_security_master(master)
    artifact = store.write_parquet("security_master", master)
    source = {
        "path": str(stock_list),
        "bytes": Path(stock_list).stat().st_size,
        "sha256": sha256_file(Path(stock_list)),
    }
    store.write_manifest(
        replace(
            manifest,
            data_files=[artifact],
            source_files=manifest.source_files + [source],
            coverage={
                **manifest.coverage,
                "active_at_source_end": int(master.active_at_source_end.sum()),
                "ended_before_source_end": int((~master.active_at_source_end).sum()),
                "lifecycle_status_counts": master.lifecycle_status.value_counts().to_dict(),
                "lifecycle_quality_counts": master.lifecycle_quality.value_counts().to_dict(),
                "lifecycle_snapshot_as_of": snapshot.as_of if snapshot else None,
            },
            checks={
                **manifest.checks,
                "unverified_lifecycle_rows": int(master.lifecycle_quality.eq("C").sum()),
            },
        )
    )
    build_trading_calendar(data_path("qlib/cn_data/calendars/day.txt"), store)
    return master


class DirectValuationProvider:
    """有界超时、有限重试的公开估值接口；无账户和令牌。"""

    def __init__(self):
        self.lock = threading.Lock()
        self.requests = 0

    def fetch(self, symbol):
        require_network()
        params = {
            "reportName": "RPT_VALUEANALYSIS_DET",
            "columns": "ALL",
            "sortColumns": "TRADE_DATE",
            "sortTypes": "1",
            "pageSize": 5000,
            "pageNumber": 1,
            "filter": f'(SECURITY_CODE="{symbol[2:]}")',
        }
        aliases = {
            "TRADE_DATE": "数据日期",
            "CLOSE_PRICE": "当日收盘价",
            "CHANGE_RATE": "当日涨跌幅",
            "TOTAL_MARKET_CAP": "总市值",
            "NOTLIMITED_MARKETCAP_A": "流通市值",
            "TOTAL_SHARES": "总股本",
            "FREE_SHARES_A": "流通股本",
            "PE_TTM": "PE(TTM)",
            "PE_LAR": "PE(静)",
            "PB_MRQ": "市净率",
            "PEG_CAR": "PEG值",
            "PCF_OCF_TTM": "市现率",
            "PS_TTM": "市销率",
        }
        last = None
        for attempt in range(2):
            try:
                data = fetch_json(
                    "https://datacenter-web.eastmoney.com/api/data/v1/get",
                    params=params,
                    timeout=20,
                )
                rows = (data.get("result") or {}).get("data")
                if not rows:
                    raise ValueError(f"no public valuation history: {symbol}")
                return (
                    pd.DataFrame(rows)
                    .rename(columns=aliases)
                    .reindex(columns=list(EASTMONEY_COLUMN_MAP))
                )
            except ValueError:
                raise
            except Exception as exc:
                last = exc
                if attempt == 0:
                    time.sleep(1)
            finally:
                with self.lock:
                    self.requests += 1
                    if self.requests % 100 == 0:
                        print(f"valuation requests: {self.requests}", flush=True)
                time.sleep(0.2)
        raise RuntimeError(str(last))


def prepare_valuation(store, workers=4, refresh=False):
    master = store.read_parquet("security_master")
    stocks = master[master.asset_type.eq("stock")]
    return sync_valuation_partitions(
        store,
        stocks.symbol.tolist(),
        active_symbols=set(stocks.loc[stocks.active_at_source_end, "symbol"]),
        provider=DirectValuationProvider(),
        workers=workers,
        refresh=refresh,
        checkpoint_every=50,
    )


def reconstructed_turnover(frame):
    shares = pd.to_numeric(frame.circulating_shares, errors="coerce")
    volume = pd.to_numeric(frame.volume, errors="coerce")
    return (volume / shares.where(shares > 0) * 100).where(volume >= 0)


def _partition_manifest(
    store, dataset, artifacts, rows, columns, provider, date_range, source, notes=()
):
    manifest = DatasetManifest(
        schema_version=1,
        dataset=dataset,
        provider=provider,
        quality_grade=QualityGrade.B,
        row_count=rows,
        columns=columns,
        data_files=artifacts,
        date_range=date_range,
        source_files=[source],
        primary_key=["symbol", "trade_date"],
        partitioning={"style": "hive", "columns": ["symbol"]},
        limitations=list(notes),
        coverage={"symbols": len(artifacts)},
        checks={"duplicate_primary_keys": 0},
    )
    store.write_manifest(manifest)
    return manifest


def ingest_reference_csv(store, csv_path, kind):
    """整表按证券聚合后落盘；兼容日期优先排序，避免分块覆盖同证券旧数据。"""
    csv_path = Path(csv_path)
    columns = (
        ["tradedate", "symbol", "pre_close", "up_limit", "down_limit"]
        if kind == "limits"
        else [
            "tradedate",
            "symbol",
            "close",
            "volume",
            "amount",
            "turn",
            "tradestatus",
            "is_st",
            "adjfactor",
        ]
    )
    frame = pd.read_csv(
        csv_path, usecols=columns, dtype={"symbol": "category"}, parse_dates=["tradedate"]
    )
    if frame.empty:
        raise ValueError("empty public reference table")
    if frame.duplicated(["symbol", "tradedate"]).any():
        raise ValueError("duplicate reference keys")
    known = set(store.read_parquet("security_master").query("asset_type == 'stock'").symbol)
    source = {
        "path": str(csv_path),
        "bytes": csv_path.stat().st_size,
        "sha256": sha256_file(csv_path),
    }
    datasets = (
        {"daily_price_limit": []}
        if kind == "limits"
        else {"daily_official_status": [], "daily_turnover": []}
    )
    total = {key: 0 for key in datasets}
    schemas = {}
    ranges = {}
    for count, (symbol, group) in enumerate(frame.groupby("symbol", observed=True, sort=True), 1):
        symbol = str(symbol).upper()
        if symbol not in known:
            continue
        if kind == "limits":
            normalized = {"daily_price_limit": normalize_dolthub_price_limits(group)}
        else:
            turn = group.rename(columns={"tradedate": "trade_date"}).copy()
            turn["symbol"] = symbol
            turn["circulating_shares"] = turn.volume * 100 / turn.turn.where(turn.turn > 0)
            turn["circulating_market_cap"] = turn.circulating_shares * turn.close
            turn = turn[
                [
                    "symbol",
                    "trade_date",
                    "close",
                    "volume",
                    "amount",
                    "turn",
                    "circulating_shares",
                    "circulating_market_cap",
                    "adjfactor",
                ]
            ].sort_values("trade_date")
            normalized = {
                "daily_official_status": normalize_dolthub_baostock_status(group),
                "daily_turnover": turn,
            }
        for dataset, data in normalized.items():
            if data.empty:
                continue
            artifact = store.write_parquet(dataset, data, filename=f"symbol={symbol}/data.parquet")
            artifact["partition_values"] = {"symbol": symbol}
            datasets[dataset].append(artifact)
            total[dataset] += len(data)
            schemas[dataset] = list(data.columns)
            lower, upper = data.trade_date.min(), data.trade_date.max()
            old = ranges.get(dataset, (lower, upper))
            ranges[dataset] = (min(old[0], lower), max(old[1], upper))
        if count % 500 == 0:
            print(f"{kind}: {count} securities normalized", flush=True)
    manifests = {}
    for dataset, artifacts in datasets.items():
        manifests[dataset] = _partition_manifest(
            store,
            dataset,
            artifacts,
            total[dataset],
            schemas[dataset],
            "dolthub/chenditc-investment-data",
            {k: date.strftime("%Y-%m-%d") for k, date in zip(("start", "end"), ranges[dataset])},
            source,
            ["历史流通股本由供应商报告成交股数和换手率反推；不使用未来股本回填。"]
            if dataset == "daily_turnover"
            else [],
        )
    return manifests


def download_industry(target):
    """站点缺中间证书时，补齐签发方链并保持证书/域名校验。"""
    target = Path(target)
    url = "https://www.swsresearch.com/swindex/pdf/SwClass2021/StockClassifyUse_stock.xls"
    receipt = target.with_suffix(".receipt.json")
    if target.exists() and receipt.exists():
        if json.loads(receipt.read_text()).get("sha256") == sha256_file(target):
            return target
    require_network()
    cert_url = "https://cacerts.digicert.com/GeoTrustG2TLSCNRSA4096SHA2562022CA1.crt"
    response = requests.get(cert_url, timeout=20)
    response.raise_for_status()
    pem = ssl.DER_cert_to_PEM_cert(response.content)
    bundle = target.parent / "sws-ca-bundle.pem"
    bundle.parent.mkdir(parents=True, exist_ok=True)
    bundle.write_text(Path(certifi.where()).read_text() + pem)
    context = ssl.create_default_context(cafile=str(bundle))
    with socket.create_connection(("www.swsresearch.com", 443), timeout=30) as connection:
        with context.wrap_socket(connection, server_hostname="www.swsresearch.com") as stream:
            stream.sendall(
                b"GET /swindex/pdf/SwClass2021/StockClassifyUse_stock.xls HTTP/1.1\r\nHost: www.swsresearch.com\r\nConnection: close\r\n\r\n"
            )
            result = http.client.HTTPResponse(stream)
            result.begin()
            payload = result.read()
            if result.status != 200:
                raise RuntimeError(f"industry download HTTP {result.status}")
    if payload[:4] != bytes.fromhex("d0cf11e0"):
        raise ValueError("industry response is not XLS")
    target.write_bytes(payload)
    receipt.write_text(
        json.dumps(
            {
                "url": url,
                "tls_verified": True,
                "sha256": sha256_file(target),
                "bytes": len(payload),
            },
            indent=2,
        )
        + "\n"
    )
    return target


def prepare_industry(store, *, refresh=False):
    folder = data_home() / "downloads/industry"
    if refresh:
        folder = folder / f"snapshot-{time.time_ns()}"
    path = download_industry(folder / "StockClassifyUse_stock.xls")
    alias = store.raw_dir / "swsresearch/industry-history/StockClassifyUse_stock.xls"
    alias.parent.mkdir(parents=True, exist_ok=True)
    if not alias.exists() or sha256_file(alias) != sha256_file(path):
        shutil.copyfile(path, alias)
    return import_shenwan_history(store, path, store.read_parquet("security_master"))


def normalize_corporate_actions(raw):
    required = {
        "SECURITY_CODE",
        "EX_DIVIDEND_DATE",
        "ASSIGN_PROGRESS",
        "PRETAX_BONUS_RMB",
        "BONUS_IT_RATIO",
    }
    if required.difference(raw):
        raise ValueError("corporate action fields missing")
    frame = raw.copy()
    frame["EX_DIVIDEND_DATE"] = pd.to_datetime(frame.EX_DIVIDEND_DATE, errors="coerce")
    frame = frame[frame.ASSIGN_PROGRESS.eq("实施分配") & frame.EX_DIVIDEND_DATE.notna()]
    records = []
    for row in frame.to_dict("records"):
        code = str(row["SECURITY_CODE"]).zfill(6)
        symbol = (
            "SH" if code.startswith("6") else "SZ" if code.startswith(("0", "3")) else "BJ"
        ) + code
        cash = pd.to_numeric(row.get("PRETAX_BONUS_RMB"), errors="coerce")
        bonus = pd.to_numeric(row.get("BONUS_IT_RATIO"), errors="coerce")
        common = {"symbol": symbol, "action_date": row["EX_DIVIDEND_DATE"]}
        if pd.notna(cash) and cash > 0:
            records.append(
                dict(common, action_type="cash_dividend", cash_per_share=float(cash) / 10)
            )
        if pd.notna(bonus) and bonus > 0:
            records.append(
                dict(common, action_type="bonus", share_multiplier=1 + float(bonus) / 10)
            )
    result = pd.DataFrame(records)
    if result.empty:
        return pd.DataFrame(
            columns=["symbol", "action_date", "action_type", "cash_per_share", "share_multiplier"]
        )
    result = result.drop_duplicates(["symbol", "action_date", "action_type"]).copy()
    result["_priority"] = result.action_type.map({"cash_dividend": 0, "bonus": 1})
    return (
        result.sort_values(["action_date", "_priority", "symbol"])
        .drop(columns="_priority")
        .reset_index(drop=True)
    )


def prepare_corporate_actions(store, start="2015-01-01", *, refresh=False):
    if not refresh and store.manifest_path("corporate_actions").exists():
        payload = store.read_manifest("corporate_actions")
        payload["quality_grade"] = QualityGrade(payload["quality_grade"])
        return store.read_parquet("corporate_actions"), DatasetManifest(**payload)
    folder = data_home() / "downloads/corporate-actions"
    folder.mkdir(parents=True, exist_ok=True)
    params = {
        "reportName": "RPT_SHAREBONUS_DET",
        "columns": "ALL",
        "pageSize": 500,
        "pageNumber": 1,
        "sortColumns": "REPORT_DATE,SECUCODE",
        "sortTypes": "1,1",
        "source": "WEB",
        "client": "WEB",
        "filter": f"(EX_DIVIDEND_DATE>='{start}')",
    }
    first = fetch_json("https://datacenter-web.eastmoney.com/api/data/v1/get", params=params)
    if not first.get("success"):
        raise ValueError(str(first.get("message")))
    count, pages = int(first["result"]["count"]), int(first["result"]["pages"])
    records = []
    sources = []
    # 更新时使用独立快照，避免分页变化导致缓存中出现漏项或重复。
    folder = folder / (f"snapshot-{time.time_ns()}" if refresh else "sorted-by-report-and-code")
    folder.mkdir(exist_ok=True)
    for page in range(1, pages + 1):
        path = folder / f"page-{page:03d}.json"
        if path.exists():
            payload = json.loads(path.read_text())
        else:
            params["pageNumber"] = page
            payload = (
                first
                if page == 1
                else fetch_json(
                    "https://datacenter-web.eastmoney.com/api/data/v1/get", params=params
                )
            )
            if not payload.get("success"):
                raise ValueError(str(payload.get("message")))
            path.write_text(json.dumps(payload, ensure_ascii=False))
            time.sleep(0.15)
        records.extend(payload["result"]["data"])
        sources.append(
            {"path": str(path), "bytes": path.stat().st_size, "sha256": sha256_file(path)}
        )
    raw = pd.DataFrame(records)
    if len(raw) != count:
        raise ValueError("incomplete corporate action pagination")
    actions = normalize_corporate_actions(raw)
    artifact = store.write_parquet("corporate_actions", actions)
    manifest = DatasetManifest(
        schema_version=1,
        dataset="corporate_actions",
        provider="eastmoney/sharebonus",
        quality_grade=QualityGrade.B,
        row_count=len(actions),
        columns=list(actions.columns),
        data_files=[artifact],
        source_files=sources,
        date_range={
            "start": str(actions.action_date.min().date()),
            "end": str(actions.action_date.max().date()),
        },
        limitations=[
            "现金在除息日按应收计入；真实到账日与持有期红利税另作保守情景。",
            "只包含已实施分红送转，配股不自动参加。",
        ],
        checks={"source_rows": count, "source_pages": pages},
    )
    store.write_manifest(manifest)
    return actions, manifest


class CachedRiskNoticeProvider:
    def __init__(self, folder):
        from .market_sync import EastmoneyRiskNoticeProvider

        self.provider = EastmoneyRiskNoticeProvider(timeout=20, retries=2)
        self.folder = Path(folder)
        self.folder.mkdir(parents=True, exist_ok=True)

    def fetch_page(self, start, end, page_index, page_size=100):
        path = self.folder / f"{start:%Y-%m-%d}__{end:%Y-%m-%d}__{page_index:04d}.json"
        if path.exists():
            return json.loads(path.read_text())
        import urllib.parse

        host = "np-anotice-stock.eastmoney.com"
        params = {
            "sr": "-1",
            "page_size": str(page_size),
            "page_index": str(page_index),
            "ann_type": "A",
            "client_source": "web",
            "f_node": "3",
            "s_node": "0",
            "begin_time": start.strftime("%Y-%m-%d"),
            "end_time": end.strftime("%Y-%m-%d"),
        }
        require_network()
        context = ssl.create_default_context()
        with socket.create_connection((host, 443), timeout=25) as raw:
            with context.wrap_socket(raw, server_hostname=host) as stream:
                resource = "/api/security/ann?" + urllib.parse.urlencode(params)
                stream.sendall(
                    f"GET {resource} HTTP/1.1\r\nHost: {host}\r\nUser-Agent: Mozilla/5.0\r\nConnection: close\r\n\r\n".encode()
                )
                response = http.client.HTTPResponse(stream)
                response.begin()
                body = response.read()
                if response.status != 200:
                    if response.status in (403, 429):
                        raise RuntimeError(f"risk notice access/rate limit HTTP {response.status}")
                    time.sleep(3)
                    fallback = self.provider.fetch_page(start, end, page_index, page_size)
                    body = json.dumps({"success": 1, "data": fallback}).encode()
        envelope = json.loads(body)
        if envelope.get("success") != 1:
            raise ValueError("risk notice envelope invalid")
        payload = envelope["data"]
        temporary = path.with_suffix(".part")
        temporary.write_text(json.dumps(payload, ensure_ascii=False))
        temporary.replace(path)
        time.sleep(0.3)
        return payload


def prepare_events(store):
    from .market_sync import collect_risk_warning_events, collect_szse_st_name_events

    calendar = pd.to_datetime(data_path("qlib/cn_data/calendars/day.txt").read_text().splitlines())
    provider = CachedRiskNoticeProvider(store.raw_dir / "eastmoney/risk_notice_pages")
    collect_szse_st_name_events(store)
    events, manifest = collect_risk_warning_events(
        store, calendar, start="2023-01-01", workers=2, provider=provider, period_frequency="W-SUN"
    )
    return events, manifest
