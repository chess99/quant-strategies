"""按预登记历史证券全集恢复type5；沿用现有安全客户端和缓存，不计算收益。"""

import argparse
from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
from decimal import Decimal
import getpass
import importlib.util
import json
import os
from pathlib import Path
import sys
import threading
import time

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
from quant_research.data.store import sha256_file
from quant_research.factors.input_cache import PROJECTED_FIELDS
from quant_research.paths import data_path

HERE = Path(__file__).resolve().parent


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def validate_response(row, symbol):
    if row["status"] not in {"success", "empty", "potential_truncation"}:
        return row["status"]
    names, items = row.get("response_fields", []), row.get("items", [])
    if items and {"ts_code", "report_type", "ann_date", "end_date"}.difference(names):
        return "response-identity-mismatch"
    try:
        for values in items:
            if len(values) != len(names):
                return "response-identity-mismatch"
            record = dict(zip(names, values))
            if record["ts_code"] != symbol or Decimal(str(record["report_type"])) != 5:
                return "response-identity-mismatch"
            datetime.strptime(str(record["ann_date"]), "%Y%m%d")
            datetime.strptime(str(record["end_date"]), "%Y%m%d")
    except (ValueError, TypeError, KeyError, ArithmeticError):
        return "response-identity-mismatch"
    return row["status"]


def collect(client, symbols, start, end, output, *, workers=4, max_requests=2500):
    if not 1 <= workers <= 4 or not 1 <= max_requests <= 2500:
        raise ValueError("collection exceeds registered concurrency/request budget")
    first, last = (datetime.strptime(value, "%Y%m%d").date() for value in (start, end))
    if first > last or not symbols or len(symbols) != len(set(symbols)):
        raise ValueError("invalid collection scope")
    output = Path(output)
    pending = deque((symbol, first, last) for symbol in symbols)
    requests, terminal, statuses, failures = 0, [], Counter(), []
    status = "collecting"
    with ThreadPoolExecutor(max_workers=workers) as executor:
        while pending and requests < max_requests:
            batch = [pending.popleft() for _ in range(min(workers, len(pending), max_requests-requests))]
            futures = [executor.submit(client.fetch, "income", dict(ts_code=symbol,
                start_date=begin.strftime("%Y%m%d"), end_date=finish.strftime("%Y%m%d"), report_type="5"),
                ",".join(PROJECTED_FIELDS)) for symbol, begin, finish in batch]
            requests += len(batch)
            for task, future in zip(batch, futures):
                symbol, begin, finish = task
                try:
                    response = future.result()
                    found = validate_response(response, symbol)
                except Exception:
                    found = "collection-input-or-transport-error"
                statuses[found] += 1
                identity = dict(ts_code=symbol, start=begin.isoformat(), end=finish.isoformat())
                if found == "potential_truncation" and begin < finish:
                    middle = begin + (finish - begin) // 2
                    pending.extend([(symbol, begin, middle), (symbol, middle + timedelta(days=1), finish)])
                elif found in {"success", "empty"}:
                    terminal.append({**identity, "status": found})
                else:
                    failures.append({**identity, "status": found})
            state = dict(status="collecting", requested_symbols=len(symbols), requests=requests,
                terminal_windows=len(terminal), pending_windows=len(pending), status_counts=dict(statuses),
                failures=failures, data_only=True, complete_vintage_proven=False)
            write(output / "progress.json", state)
            if requests % 40 < workers or failures or not pending:
                print(json.dumps({key: state[key] for key in ("requests", "terminal_windows", "pending_windows", "status_counts")} ), flush=True)
            if failures:
                status = "stopped-on-input-or-access-failure"
                break
    if not failures:
        status = "request-scope-complete" if not pending else "request-budget-reached"
    state["status"] = status
    write(output / "progress.json", state)
    write(output / "request-windows.json", terminal)
    return state


def load_plan(path):
    plan = json.loads(Path(path).read_text())
    source = (ROOT / plan["symbols_source"]).resolve()
    if not source.is_relative_to(ROOT) or sha256_file(source) != plan["symbols_sha256"]:
        raise ValueError("registered symbol scope changed")
    symbols = json.loads(source.read_text())["symbols"]
    if len(symbols) != plan["symbol_count"] or plan["report_type"] != "5":
        raise ValueError("registered original income scope differs")
    return plan, symbols


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, default=HERE / "income-original-recovery-plan.json")
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--endpoint")
    parser.add_argument("--cache", type=Path,
        default=data_path("quant-research/experiments/personal-active-quant/h1-tushare"))
    parser.add_argument("--output", type=Path,
        default=data_path("quant-research/experiments/factor-research/income-original-recovery"))
    args = parser.parse_args()
    plan, symbols = load_plan(args.plan)
    if not args.execute:
        print(json.dumps(dict(status="registered-data-plan", symbols=len(symbols), report_type="5",
            start=plan["start"], end=plan["end"], max_requests=plan["max_requests"])))
        return
    token = os.environ.get("PERSONAL_QUANT_TUSHARE_TOKEN")
    if not token:
        if not sys.stdin.isatty():
            raise ValueError("existing credential environment or hidden terminal input required")
        token = getpass.getpass("请输入既有订阅访问凭据（不回显）：")
    path = ROOT / "studies/personal-active-quant/h1_tushare.py"
    spec = importlib.util.spec_from_file_location("factor_original_client", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    pace_lock, next_request = threading.Lock(), [0.]
    def pace():
        with pace_lock:
            time.sleep(max(0., next_request[0] - time.monotonic()))
            next_request[0] = time.monotonic() + plan["minimum_request_interval_seconds"]
    client = module.TushareClient(args.endpoint, token, cache_dir=args.cache,
                                 max_attempts=plan["max_attempts"], limiter=pace)
    result = collect(client, symbols, plan["start"], plan["end"], args.output,
        workers=plan["workers"], max_requests=plan["max_requests"])
    result["plan_sha256"] = sha256_file(args.plan)
    write(args.output / "receipt.json", result)
    if result["status"] != "request-scope-complete":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
