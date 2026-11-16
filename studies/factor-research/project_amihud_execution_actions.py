"""核验具体官方行动原件，在数据层投影后调用冻结phase0 runner。"""

import argparse
from copy import deepcopy
import hashlib
import importlib.util
import json
from pathlib import Path
import re
import sys
from urllib.parse import urlsplit


ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
RUNNER_PATH = ROOT / "studies/amihud-liquidity-premium/run_strict_cases.py"
spec = importlib.util.spec_from_file_location("amihud_specific_execution_projection", RUNNER_PATH)
RUNNER = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = RUNNER
spec.loader.exec_module(RUNNER)
DEFAULT_REVIEW = HERE / "inputs/amihud-execution-action-review.json"


def validate(review, originals):
    if review.get("changes_strategy_rules") is not False or not isinstance(review.get("entries"), list):
        raise ValueError("invalid execution source review")
    keys = set()
    for entry in review["entries"]:
        key, document = entry["event_key"], entry["document"]
        if not re.fullmatch(r"(?:SH|SZ)\d{6}@\d{4}-\d{2}-\d{2}", key) or key in keys:
            raise ValueError("invalid or duplicate exact event key")
        keys.add(key)
        ex = key.split("@")[1]
        if RUNNER.ACTION_AUDIT.term_problems(entry["terms"], ex):
            raise ValueError("invalid official action terms")
        url = urlsplit(document["url"])
        if (url.scheme != "https" or url.hostname != "static.cninfo.com.cn" or url.username or url.password
                or not re.fullmatch(r"/finalpage/\d{4}-\d{2}-\d{2}/\d+\.PDF", url.path)
                or url.path.split("/")[2] != document["published_on"] or document["published_on"] >= ex):
            raise ValueError("invalid official publication source/date")
        if Path(document["file"]).name != document["file"]:
            raise ValueError("original filename must be a basename")
        payload = (Path(originals) / document["file"]).read_bytes()
        if not payload.startswith(b"%PDF-") or hashlib.sha256(payload).hexdigest() != document["sha256"]:
            raise ValueError("official document fingerprint mismatch")
    return sorted(keys)


def self_test(review, originals):
    validate(review, originals)
    for field, value in (("sha256", "0" * 64), ("published_on", "2030-01-01"),
                         ("url", "https://example.com/finalpage/2016-05-05/1202294159.PDF")):
        changed = deepcopy(review); changed["entries"][0]["document"][field] = value
        try:
            validate(changed, originals)
        except ValueError:
            continue
        raise AssertionError("invalid source accepted: " + field)
    changed = deepcopy(review); changed["entries"].append(deepcopy(changed["entries"][0]))
    try:
        validate(changed, originals)
    except ValueError:
        pass
    else:
        raise AssertionError("duplicate event accepted")
    changed = deepcopy(review); changed["entries"][0]["terms"]["capital_conversion_rate"] = .5
    try:
        validate(changed, originals)
    except ValueError:
        pass
    else:
        raise AssertionError("inconsistent components accepted")
    return dict(passed=True, invalid_cases_rejected=5)


def project(inputs, review, originals, review_path):
    keys = validate(review, originals)
    rows = []
    for entry in review["entries"]:
        if entry["event_key"].split("@")[0] not in inputs.market.symbols:
            raise ValueError("reviewed event is outside the original signal universe")
        rows.append(dict(event_key=entry["event_key"], reviewed_terms=entry["terms"],
            economic_term_status="sufficient-for-this-known-key", original_document_ids=[entry["document"]["url"]]))
    inputs.actions, inputs.unresolved_actions = RUNNER.canonical_projection(
        inputs.actions, inputs.unresolved_actions, dict(events=rows))
    inputs.metadata.update(additional_canonical_keys=keys,
        additional_execution_action_review_sha256=hashlib.sha256(Path(review_path).read_bytes()).hexdigest(),
        additional_projection_source="studies/factor-research/project_amihud_execution_actions.py",
        additional_projection_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        canonical_projected_keys=58 + len(keys), unresolved_action_candidates=len(inputs.unresolved_actions))
    return inputs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--review", type=Path, default=DEFAULT_REVIEW)
    parser.add_argument("--originals", type=Path, default=RUNNER.ACTION_AUDIT.DEFAULT_WORK / "originals")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--cash-dividend-tax", type=float, choices=(0., .20), default=0.)
    parser.add_argument("--variants", nargs="+", choices=RUNNER.STRICT.VARIANTS, default=list(RUNNER.STRICT.VARIANTS))
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    args.output = args.output or (RUNNER.DEFAULT_OUTPUT if args.cash_dividend_tax == 0.
                                  else RUNNER.DEFAULT_OUTPUT / "cash-tax-20")
    RUNNER.LEGACY.forbid_network()
    review = json.loads(args.review.read_text())
    checks = self_test(review, args.originals)
    print(json.dumps(dict(stage="source-verified", keys=validate(review, args.originals), checks=checks)), flush=True)
    if args.verify_only:
        return
    inputs = RUNNER.prepare_inputs(RUNNER.ResearchDataStore(), RUNNER.ACTION_AUDIT.DEFAULT_CACHE,
        HERE / "inputs/amihud-action-audit.json")
    project(inputs, review, args.originals, args.review)
    inputs.metadata["cash_dividend_tax_assumption"] = args.cash_dividend_tax
    inputs.metadata["tax_model"] = "fixed reserve; not holding-period FIFO or actual broker debit timing"
    RUNNER._json(args.output / "input-summary.json", inputs.metadata)
    RUNNER._json(args.output / "unresolved-actions.json.gz", inputs.unresolved_actions)
    RUNNER._json(args.output / "lifecycle-inputs.json.gz", inputs.lifecycle_events.to_dict("records"))
    missing, cases = set(), []
    for variant in args.variants:
        status = RUNNER.run_case(inputs, variant, args.output / (variant + "__phase-0"),
                                 cash_dividend_tax=args.cash_dividend_tax)
        if status["status"] == "passed-private-account":
            RUNNER.write_local_result_manifest(args.output / (variant + "__phase-0"), status,
                source_paths=[RUNNER_PATH, Path(__file__), RUNNER.HERE / "strict_replay.py",
                    ROOT / "studies/personal-active-quant/account.py", RUNNER.STRICT.RESEARCH.source_path(variant)], repo_root=ROOT)
        for row in status.get("prefix_held_action_conflicts", status.get("held_action_conflicts", [])):
            if "vendor-dividend-coverage-unresolved" in row["reasons"]:
                missing.add(row["symbol"])
        brief = {key: status[key] for key in ("status", "variant", "phase", "reason", "native_input_failure") if key in status}
        brief["blocking_key_count"] = len(status.get("blocking_event_keys", []))
        brief["blocking_event_keys_first_12"] = status.get("blocking_event_keys", [])[:12]
        cases.append(brief); print(json.dumps(brief, ensure_ascii=False), flush=True)
    RUNNER._json(args.output / "needed-dividend-scope.json", dict(
        ts_codes=sorted(symbol[2:] + "." + symbol[:2] for symbol in missing), cases=cases,
        changes_strategy_universe=False, contains_wealth_results=False))


if __name__ == "__main__":
    main()
