"""新参数包装默认0延迟与已归档四账中两税20账的逐表精确回归。"""

import argparse
import csv
from datetime import date
import gzip
import hashlib
import json
from pathlib import Path
import subprocess


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
ARCHIVE = HERE / "results/2026-11-16__strict-phase0-account"


def compare(archive, current, *, execution_commit=None):
    prior = json.loads((Path(archive) / "manifest.json").read_text())
    actual = json.loads((Path(current) / "manifest.json").read_text())
    if actual.get("status") != "passed-private-account":
        raise ValueError("default case has not passed input and ledger acceptance")
    expected_metrics = dict(prior["metrics"])
    calendar_cagr = expected_metrics.pop("calendar_cagr", None)
    if expected_metrics != actual["metrics"] or prior["parameters"] != actual["parameters"]:
        raise ValueError("default metrics or economic parameters changed")
    tables = []
    old_paths = sorted((Path(archive) / "raw").glob("*.csv.gz"))
    if {path.name for path in old_paths} != {path.name for path in (Path(current) / "raw").glob("*.csv.gz")}:
        raise ValueError("default table set changed")
    for old in old_paths:
        with gzip.open(old, "rb") as stream:
            expected = stream.read()
        with gzip.open(Path(current) / "raw" / old.name, "rb") as stream:
            observed = stream.read()
        if expected != observed:
            raise ValueError("default table changed: " + old.name)
        tables.append(dict(table=old.name, uncompressed_bytes=len(observed),
            sha256=hashlib.sha256(observed).hexdigest(), exact_bytes_equal=True))
    if calendar_cagr is not None:
        # 正式归档额外派生的自然年指标，起点是首笔交易前一交易日2014-12-31。
        with gzip.open(Path(current) / "raw/equity.csv.gz", "rt") as stream:
            last = list(csv.DictReader(stream))[-1]
        days = (date.fromisoformat(last["trade_date"]) - date(2014, 12, 31)).days
        recalculated = (float(last["total_value"]) / actual["parameters"]["initial_cash"]) ** (365.25 / days) - 1.
        if calendar_cagr != recalculated:
            raise ValueError("derived calendar CAGR changed")
    recorded = dict(actual.get("execution_source_sha256", {}))
    legacy_inputs = actual.get("inputs")
    if isinstance(legacy_inputs, dict):
        recorded.update(legacy_inputs.get("source_sha256", {}))
    sources = {}
    if execution_commit is not None:
        for relative in actual.get("source", {}).get("files", []):
            payload = subprocess.run(["git", "show", execution_commit + ":" + relative], cwd=ROOT,
                check=True, capture_output=True).stdout
            fingerprint = hashlib.sha256(payload).hexdigest()
            if relative in recorded and recorded[relative] != fingerprint:
                raise ValueError("declared executed commit conflicts with recorded input source")
            sources[relative] = fingerprint
    return dict(status="exact-default-equivalence", metrics_equal=True, parameters_equal=True,
        tables=tables, compared_tables=len(tables),
        execution_source_sha256=sources or recorded,
        source_hash_method="declared executed Git commit crosschecked against stored input-source hashes; not current working-tree files",
        prior_manifest_sha256=hashlib.sha256((Path(archive) / "manifest.json").read_bytes()).hexdigest(),
        current_manifest_sha256=hashlib.sha256((Path(current) / "manifest.json").read_bytes()).hexdigest(),
        note="解压CSV逐字节及全部原生metrics、经济参数及归档额外自然年CAGR精确一致；gzip头时间戳不参与比较。")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--matrix-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--execution-commit", required=True)
    args = parser.parse_args()
    results = {}
    for variant in ("baseline", "low-touch"):
        case = variant + "__phase-00__slip-15bp__capital-1000000__cash-tax-20__delay-0__adv-1pct"
        results[variant] = compare(ARCHIVE / (variant + "__cash-tax-20"), args.matrix_root / case,
                                  execution_commit=args.execution_commit)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(dict(study_id="amihud-strict-default-regression", status="passed",
        execution_implementation_commit=args.execution_commit,
        compared_tables=sum(row["compared_tables"] for row in results.values()), cases=results,
        source=dict(kind="local-reference", files=["studies/amihud-liquidity-premium/verify_default_regression.py"])),
        ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(dict(status="passed", tables=sum(row["compared_tables"] for row in results.values()))))


if __name__ == "__main__":
    main()
