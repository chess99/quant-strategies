"""经济53账户的固定汇总：先核全组来源，再全账本重审及原始指标复算。"""

import argparse
import importlib.util
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
from types import SimpleNamespace

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
from quant_research.result_export import local_code_source, write_local_result_manifest


def imported(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


ACCOUNTS = imported("economic_summary_accounts", HERE / "run_economic_accounts.py")
FULL = imported("economic_summary_full_diagnostics", HERE / "evaluate_economic_full_factors.py")
sha, digest, plain, write_json = ACCOUNTS.sha, ACCOUNTS.digest, ACCOUNTS.plain, ACCOUNTS.write_json
ENTRY = "studies/factor-research/summarize_economic_accounts.py"
REQUIRED_SOURCES = tuple(dict.fromkeys((*ACCOUNTS.REQUIRED_SOURCES, *FULL.REQUIRED_SOURCES, ENTRY)))
SIGNAL_RAW = ("equity", "orders", "trades", "cash", "holdings", "actions", "plans",
              "receivables", "lifecycle", "policy-plans", "policy-targets", "policy-events")
REFERENCE_RAW = SIGNAL_RAW[:8]
COUNTS = ("new_signal_runs", "reused_signal_accounts", "new_reference_runs", "reused_reference_accounts")
MAX_ARCHIVE_BYTES = 25 * 1024 * 1024
MANAGED = ("manifest.json", "report.md", "case-metrics.csv", "yearly-returns.csv", "stage-metrics.csv",
           "fees.csv", "paired-differences.csv", "annual-models.json", "evidence.json", "accounts")


def require(value, message):
    if not value:
        raise ValueError(message)


def read(path):
    return json.loads(Path(path).read_text())


def expected_pairs(plan):
    pairs = []
    def add(left, right, kind):
        pairs.append(dict(left=left, right=right, kind=kind))
    add("augmented20-selected", "baseline16-selected", "increment")
    add("augmented20-simple", "baseline16-simple", "increment")
    add("augmented20-selected", "augmented20-simple", "model")
    for item in plan["experiments"]["primary_signal_accounts"]:
        for case in plan["experiments"]["benchmark_references"]["cases"]:
            add(item["id"], case + "__capital-" + str(plan["cost"]["primary_capital"]), "primary-reference")
    for item in plan["experiments"]["new_family_ablations"]:
        add(item["id"], "augmented20-selected", "ablation")
    for case in plan["experiments"]["execution_ablations"]:
        add(case, "augmented20-selected", "ablation")
    scenarios = ACCOUNTS.registered_specs(plan)
    for row in scenarios:
        if row["case"] == "augmented20-selected" and row["group"] == "stress":
            add(row["id"], row["id"].replace("augmented20-selected", "baseline16-selected", 1), "matched-stress")
    for score in ("simple", "selected"):
        for row in scenarios:
            if row["case"] == "augmented20-" + score and row["group"] == "capacity":
                add(row["id"], row["id"].replace("augmented20-", "baseline16-", 1), "matched-capacity")
    return pairs


def reporting_contract(plan):
    reporting = plan.get("reporting", {}).get("account_summary", {})
    stats = reporting.get("paired_statistics", {})
    require(reporting.get("paired_definitions") == "economic-fixed-pairs-2026-11-18"
        and reporting.get("pairs") == expected_pairs(plan)
        and all(stats.get(k) == v for k, v in dict(blocks_sessions=[20, 60], replications=2000,
            seed=20261116, annualization=250, statistic="annual_mean_daily_return_difference").items())
        and reporting.get("fixed_stages") == [dict(id="2023-2024", start="2023-01-01", end="2024-12-31"),
            dict(id="2025-2026", start="2025-01-01", end="2026-10-23")]
        and reporting.get("missingness_reconstruction_policy") ==
            "required-separate-X-only-coverage-and-selected-vintage-audit;no-imputed-financial-values;counterfactual-net-returns-not-evaluated",
        "economic reporting contract differs from registered pairs/statistics/stages")
    ids = {row["id"] for row in ACCOUNTS.registered_specs(plan)}
    require(len(reporting["pairs"]) == 32 and all(row["left"] in ids and row["right"] in ids
        for row in reporting["pairs"]), "economic reporting pair identities incomplete")
    return reporting


def bind(files, path, expected=None):
    path = Path(path)
    require(path.is_file() and not path.is_symlink(), "required evidence file missing or symbolic")
    actual = sha(path)
    require(expected is None or actual == expected, "evidence SHA mismatch")
    if path in files:
        require(files[path] == actual, "evidence changed while preflighting")
    files[path] = actual


def unchanged(checked):
    ACCOUNTS.verify_prepared(checked.prepared)
    require(all(path.is_file() and sha(path) == fingerprint for path, fingerprint in checked.files.items()),
            "bound summary input changed after preflight")


def full_diagnostic_binding(directory, prepared, files):
    release = FULL.load_release(prepared.plan_path)
    directory = Path(directory)
    bind(files, directory / "manifest.json")
    for stage in FULL.STAGES:
        for name in ("per-date.csv", "estimates.csv", "coverage.json"):
            bind(files, directory / "raw" / stage / name)
    value = read(directory / "manifest.json")
    require(value.get("plan_sha256") == prepared.plan_sha256
        and value.get("accepted_model_input") == prepared.plan["accepted_full_input"]
        and value.get("execution_source_window_sha256") == prepared.sources
        and value.get("fixed_prefix_provenance") == prepared.plan["source_freeze"]["diagnostic_bindings"]
        and value.get("experiment_id") == release.development["experiment_id"]
        and set(value.get("stages_executed_this_run", [])) == set(FULL.STAGES)
        and value.get("by_q_artifact") == "raw/trial-ledger.json", "full60 diagnostic source/plan mismatch")
    bind(files, directory / "raw/trial-ledger.json")
    ledger = read(directory / "raw/trial-ledger.json")
    adjusted = FULL.adjust_complete_ledger(ledger, release.development)
    require(adjusted["executed_hypotheses"] == 60 and adjusted["not_run_hypotheses"] == 0
        and adjusted["ledger"] == ledger, "full60 ledger incomplete or adjustment differs")
    for key, expected in adjusted.items():
        if key != "ledger":
            require(value.get(key) == expected, "full60 terminal counts differ from ledger")
    fixed = {row["trial_id"]: row for row in release.prefix_ledger if row["execution_status"] != "not-run"}
    for row in ledger:
        if row["trial_id"] in fixed:
            original = dict(fixed[row["trial_id"]]); original["by_q"] = row["by_q"]
            require(original == row, "original prefix20 changed in full60 ledger")
    bind(files, directory / "pre-y.json")
    before = read(directory / "pre-y.json")
    require(before.get("target_values_read") is False and before.get("plan_sha256") == prepared.plan_sha256
        and before.get("eligibility_sha256") == value.get("pre_y_eligibility_sha256")
        and isinstance(before.get("eligibility_sha256"), str) and len(before["eligibility_sha256"]) == 64,
        "full diagnostic pre-Y identity differs")
    bind(files, directory / "pre-y-eligibility.parquet", before["eligibility_sha256"])
    for path in directory.rglob("*"):
        if path.is_file():
            bind(files, path)
    return value


def preflight(accounts, *, prepared, full_diagnostics):
    """全53身份及所有字节先闭合；不读取任何账户CSV或输出绩效。"""
    ACCOUNTS.verify_prepared(prepared)
    reporting = reporting_contract(prepared.plan)
    files = {}
    bind(files, prepared.plan_path, prepared.plan_sha256)
    sources = prepared.plan["source_freeze"]["algorithm_sources"]
    require(set(REQUIRED_SOURCES).issubset(sources), "economic summary source freeze incomplete")
    for name, expected in sources.items():
        path = (ROOT / name).resolve()
        require(path.is_relative_to(ROOT), "summary source escapes repository")
        bind(files, path, expected)
    for name, directory in prepared.directories.items():
        bind(files, directory / "summary.json", prepared.versions[name + "_summary_sha256"])
    for name, artifacts in prepared.artifacts.items():
        for key, path in artifacts.items():
            bind(files, path, prepared.loaded_artifact_sha256[name][key])
    score_dir = prepared.directories["scores"]
    folds = read(score_dir / "summary.json").get("folds")
    expected_folds = {(case, fold["year"]) for case in ACCOUNTS.SCORES.CASES
                      for fold in ACCOUNTS.SCORES.fold_schedule(prepared.plan["evaluation"]["end"])}
    audit_fields = {"case_id", "year", "selected_learning_model", "selection_status", "representatives",
                    "signs", "fit_audit", "released_learning", "outer_targets_scored"}
    require(isinstance(folds, list) and len(folds) == 20
        and all(isinstance(row, dict) and audit_fields.issubset(row) for row in folds)
        and len({(row["case_id"], row["year"]) for row in folds}) == 20
        and {(row["case_id"], row["year"]) for row in folds} == expected_folds
        and all(row["outer_targets_scored"] is False and isinstance(row["fit_audit"], dict)
            and isinstance(row["representatives"], list) and isinstance(row["signs"], dict)
            and isinstance(row["selection_status"], str) and isinstance(row["released_learning"], dict)
            and "model_id" in row["released_learning"]
            and row["released_learning"]["model_id"] == row["selected_learning_model"] for row in folds),
        "complete unique five-case/four-year model audit required")
    bind(files, score_dir / "pre-y.json")
    score_before = read(score_dir / "pre-y.json")
    require(score_before.get("target_values_read") is False
        and score_before.get("accepted_input") == prepared.plan["accepted_full_input"]
        and isinstance(score_before.get("eligibility_sha256"), str) and len(score_before["eligibility_sha256"]) == 64,
        "scores pre-Y accepted-input identity differs")
    bind(files, score_dir / "pre-y-eligibility.parquet", score_before["eligibility_sha256"])
    full = full_diagnostic_binding(full_diagnostics, prepared, files)
    diagnostic_before = read(Path(full_diagnostics) / "pre-y.json")
    require(score_before.get("requested_rows") == diagnostic_before.get("requested_cells")
        and score_before.get("common20_rows") == diagnostic_before.get("common20_cells")
        and type(score_before.get("requested_rows")) is int and score_before["requested_rows"] > 0
        and type(score_before.get("common20_rows")) is int and 0 <= score_before["common20_rows"] <= score_before["requested_rows"],
        "score/diagnostic pre-Y grid counts differ")
    accounts = Path(accounts)
    bind(files, accounts / "matrix-summary.json")
    matrix = read(accounts / "matrix-summary.json")
    scenarios = ACCOUNTS.registered_specs(prepared.plan)
    recorded = matrix.get("scenarios", [])
    require(matrix.get("status") == "completed-selected-registered-accounts"
        and matrix.get("all_passed") is True and matrix.get("full_registered_matrix_complete") is True
        and matrix.get("plan_sha256") == prepared.plan_sha256
        and len(recorded) == len(scenarios) == 53
        and len({row["id"] for row in recorded}) == 53
        and {row["id"] for row in recorded} == {row["id"] for row in scenarios}, "full53 matrix required")
    records = {row["id"]: row for row in recorded}
    counts = dict.fromkeys(COUNTS, 0)
    manifests = {}
    for scenario in scenarios:
        identity, reference = scenario["id"], scenario["group"] == "reference"
        record = records[identity]
        require(all(record.get(k) == v for k, v in scenario.items())
            and record.get("status") == "passed-independent-economic-account"
            and type(record.get("reference_reused")) is bool and type(record.get("signal_reused")) is bool
            and not (record["reference_reused"] and record["signal_reused"])
            and not (reference and record["signal_reused"] or not reference and record["reference_reused"]),
            "matrix scenario/reuse identity mismatch: " + identity)
        key = ("reused_reference_accounts" if record["reference_reused"] else "new_reference_runs") if reference else (
            "reused_signal_accounts" if record["signal_reused"] else "new_signal_runs")
        counts[key] += 1
        folder = accounts / identity
        require(not folder.is_symlink(), "symbolic account folder is not immutable evidence")
        require(not (folder / "failure.json").exists(), "failed account retained: " + identity)
        bind(files, folder / "manifest.json")
        manifest = read(folder / "manifest.json")
        spec, parameters, _ = ACCOUNTS.parameters_for(scenario["case"], prepared, **scenario["arguments"])
        require(manifest.get("status") == "passed-independent-economic-account"
            and manifest.get("case") == scenario["case"] and manifest.get("parameters") == parameters
            and manifest.get("execution_source_window_sha256") == prepared.sources
            and manifest.get("adoption") is False, "account parameters/source mismatch: " + identity)
        dates = prepared.benchmark_calendar if reference else prepared.calendar
        dates = dates[(dates >= prepared.plan["evaluation"]["start"]) & (dates <= prepared.plan["evaluation"]["end"])]
        if reference:
            require(manifest.get("reference_binding") == ACCOUNTS.reference_binding(scenario["case"], prepared, parameters, dates),
                    "reference execution identity differs: " + identity)
        else:
            expected = dict(matrix_scenario=scenario, plan_sha256=prepared.plan_sha256,
                accepted_model_input=prepared.plan["accepted_full_input"], input_versions=prepared.versions,
                loaded_artifact_sha256=prepared.loaded_artifact_sha256, score_case=spec["score_case"],
                score_column=spec["score_column"], outer_predictions_sha256=prepared.loaded_artifact_sha256["scores"][spec["score_case"]],
                source=local_code_source([ROOT / name for name in ACCOUNTS.REQUIRED_SOURCES], repo_root=ROOT))
            require(all(manifest.get(k) == v for k, v in expected.items()), "signal prediction/scenario source differs: " + identity)
        require(isinstance(manifest.get("validation_sha256"), str) and len(manifest["validation_sha256"]) == 64,
                "saved validation SHA missing: " + identity)
        bind(files, folder / "validation.json", manifest["validation_sha256"])
        validation = read(folder / "validation.json")
        require(validation.get("all_passed") is True and validation.get("scope") == "full-ledger"
            and (reference or validation.get("reported_metrics_checked") is True), "saved independent audit is incomplete: " + identity)
        raw = folder / "raw"
        hashes = manifest.get("raw_artifact_sha256", {})
        required = {name + ".csv.gz" for name in (REFERENCE_RAW if reference else SIGNAL_RAW)}
        require(isinstance(hashes, dict) and required.issubset(hashes) and raw.is_dir()
            and not raw.is_symlink()
            and {path.name for path in raw.iterdir()} == set(hashes)
            and all(Path(name).name == name and name.endswith(".csv.gz") for name in hashes), "raw ledger inventory differs: " + identity)
        for name, expected in hashes.items():
            require(isinstance(expected, str) and len(expected) == 64, "raw ledger SHA missing: " + identity)
            bind(files, raw / name, expected)
        if record["reference_reused"]:
            bind(files, folder / "reuse-reference.json")
            proof = read(folder / "reuse-reference.json")
            require(manifest.get("reference_reused") is True and proof.get("raw_directory") == "raw"
                and proof.get("raw_artifact_sha256") == hashes
                and proof.get("original_manifest_sha256") == manifest.get("original_manifest_sha256") == record.get("original_manifest_sha256")
                and proof.get("original_source") == manifest.get("original_source") == record.get("original_source")
                and proof.get("verifier_source_sha256") == manifest.get("reuse_verifier_source_sha256") == sha(HERE / "run_economic_accounts.py"),
                "reference reuse proof missing or changed: " + identity)
        else:
            require(manifest.get("reference_reused") is not True or not reference, "reference reuse count contradicts account proof")
        manifests[identity] = manifest
    require(all(matrix.get(k) == v for k, v in counts.items()), "matrix actual run/reuse counts differ")
    checked = SimpleNamespace(accounts=accounts, prepared=prepared, files=files, scenarios=scenarios,
        records=records, manifests=manifests, counts=counts, reporting=reporting, full_diagnostics=full)
    unchanged(checked)
    return checked


def full_audit(checked):
    """已有入口重新核全部实际持仓路径与完整账本；不调用原生交易执行器。"""
    unchanged(checked)
    for row in checked.scenarios:
        folder = checked.accounts / row["id"]
        result = (ACCOUNTS.try_reference(folder, row["case"], prepared=checked.prepared,
            capital=row["arguments"]["capital"]) if row["group"] == "reference" else
            ACCOUNTS.try_signal(folder, row, prepared=checked.prepared))
        require(result is not None, "fresh full account audit failed: " + row["id"])
    unchanged(checked)


def interval(values, block, seed=20261116):
    """固定20/60交易日循环块；已实现均值差，不重拟合，不解释为CAGR区间。"""
    x = np.asarray(values, dtype=float)
    if len(x) < 2 or not np.isfinite(x).all():
        return None
    rng = np.random.default_rng(seed)
    starts = rng.integers(0, len(x), size=(2000, int(np.ceil(len(x) / block))))
    indices = (starts[:, :, None] + np.arange(block)[None, None, :]) % len(x)
    means = x[indices.reshape(2000, -1)[:, :len(x)]].mean(axis=1) * 250
    return np.quantile(means, [.025, .975]).tolist()


def paired_difference(left, right, definition):
    require(pd.Index(left.trade_date).equals(pd.Index(right.trade_date)), "paired account calendars differ")
    delta = left.daily_return.to_numpy(float) - right.daily_return.to_numpy(float)
    require(np.isfinite(delta).all(), "paired returns contain unknown values")
    row = dict(definition, sessions=len(delta), annual_mean_daily_return_difference=float(delta.mean() * 250) if len(delta) else None,
        tracking_error=float(delta.std(ddof=1) * np.sqrt(250)) if len(delta) > 1 else None,
        interval_status="defined" if len(delta) > 1 else "insufficient-paired-sessions")
    for block in (20, 60):
        bounds = interval(delta, block)
        row.update({f"block{block}_low": bounds[0] if bounds is not None else None,
                    f"block{block}_high": bounds[1] if bounds is not None else None})
    return row


def raw_metrics(equity, trades, initial, validator):
    require(not equity.empty and not equity.trade_date.duplicated().any(), "account calendar empty or duplicate")
    dates = pd.DatetimeIndex(pd.to_datetime(equity.trade_date))
    require(dates.is_monotonic_increasing and dates.tz is None, "account calendar invalid")
    values = pd.to_numeric(equity.total_value, errors="raise").to_numpy(float)
    require(np.isfinite(values).all() and (values > 0).all(), "account wealth missing or nonpositive")
    returns = values / np.r_[initial, values[:-1]] - 1
    require(np.isfinite(equity.daily_return.to_numpy(float)).all()
        and np.allclose(returns, equity.daily_return.to_numpy(float), atol=1e-11, rtol=1e-9), "raw daily returns differ from wealth")
    result = validator._metrics(values, initial, trades, dates)
    if len(values) < 2:
        result.update(sharpe=None, annualized_volatility=None)
    cash = pd.to_numeric(equity.cash, errors="raise").to_numpy(float) / values
    require(np.isfinite(cash).all(), "raw cash ratio missing")
    result.update(annualized_turnover=result["turnover"] * 250 / len(values),
                  average_cash_ratio=float(cash.mean()), maximum_cash_ratio=float(cash.max()))
    return plain(result)


def metrics_match(actual, reported):
    for key, value in actual.items():
        require(key in reported, "reported account metric missing")
        expected = reported[key]
        if isinstance(value, dict):
            require(set(value) == set(expected), "reported yearly metric calendar differs")
            metrics_match(value, expected)
        elif value is None:
            require(expected is None, "undefined metric was filled")
        else:
            require(expected is not None and np.isfinite(float(expected))
                and np.isclose(value, expected, atol=1e-9, rtol=1e-8), "reported account metric differs from independent raw recomputation")


def period_metrics(equity, trades, initial, start, end, validator):
    dates = pd.to_datetime(equity.trade_date)
    selected = (dates >= start) & (dates <= end)
    if not selected.any():
        return dict(status="undefined-no-sessions", sessions=0)
    first = int(np.flatnonzero(selected)[0])
    opening = float(initial if first == 0 else equity.total_value.iloc[first - 1])
    subset = equity.loc[selected].reset_index(drop=True)
    trade_dates = pd.to_datetime(trades.trade_date)
    local_trades = trades.loc[(trade_dates >= start) & (trade_dates <= end)]
    return dict(status="defined", sessions=len(subset), **raw_metrics(subset, local_trades, opening, validator))


def calculate(checked):
    unchanged(checked)
    validator = ACCOUNTS.native_modules()[1]
    metrics, yearly, stages, fees, equities = [], [], [], [], {}
    for row in checked.scenarios:
        identity = row["id"]; folder = checked.accounts / identity
        equity = ACCOUNTS.read_frame(folder / "raw", "equity")
        trades = ACCOUNTS.read_frame(folder / "raw", "trades")
        held = ACCOUNTS.read_frame(folder / "raw", "holdings")
        manifest = checked.manifests[identity]
        dates = pd.DatetimeIndex(pd.to_datetime(equity.trade_date))
        expected = checked.prepared.benchmark_calendar if row["group"] == "reference" else checked.prepared.calendar
        expected = expected[(expected >= checked.prepared.plan["evaluation"]["start"]) & (expected <= checked.prepared.plan["evaluation"]["end"])]
        require(dates.equals(expected), "account calendar differs from frozen input: " + identity)
        initial = manifest["parameters"]["initial_cash"]
        actual = raw_metrics(equity, trades, initial, validator)
        metrics_match(actual, manifest["metrics"])
        counts = (held.loc[pd.to_numeric(held.shares, errors="raise").gt(0)].groupby("trade_date").size()
                  if not held.empty else pd.Series(dtype=float))
        coverage = counts.reindex(equity.trade_date, fill_value=0)
        base = dict(scenario=identity, case=row["case"], group=row["group"], **row["arguments"])
        base["capital"] = initial
        metrics.append(dict(base, **{k: v for k, v in actual.items() if not isinstance(v, dict)},
            average_held_securities=float(coverage.mean()), fraction_sessions_with_holdings=float(coverage.gt(0).mean())))
        for year in range(2023, 2027):
            local = period_metrics(equity, trades, initial, f"{year}-01-01", f"{year}-12-31", validator)
            yearly.append(dict(base, year=year, status=local["status"], sessions=local["sessions"],
                return_value=local.get("total_return")))
        for stage in checked.reporting["fixed_stages"]:
            local = period_metrics(equity, trades, initial, stage["start"], stage["end"], validator)
            stages.append(dict(base, stage=stage["id"], start=stage["start"], end=stage["end"],
                **{k: v for k, v in local.items() if not isinstance(v, dict)}))
        fees.append(dict(base, **{key: float(pd.to_numeric(trades[key], errors="raise").sum())
            for key in ("commission", "stamp_tax", "transfer_fee")},
            gross_traded=float(pd.to_numeric(trades.gross_value, errors="raise").sum()), filled_orders=len(trades)))
        equities[identity] = equity
    by_id = {row["scenario"]: row for row in metrics}
    pairs = []
    for definition in checked.reporting["pairs"]:
        left, right = definition["left"], definition["right"]
        pair = paired_difference(equities[left], equities[right], definition)
        pair["cagr_difference"] = by_id[left]["annualized_return"] - by_id[right]["annualized_return"]
        pairs.append(pair)
    unchanged(checked)
    return dict(metrics=metrics, yearly=yearly, stages=stages, fees=fees, pairs=pairs)


def render_report(result, tables):
    rows = {row["scenario"]: row for row in tables["metrics"]}
    ids = ["baseline16-simple", "baseline16-selected", "augmented20-simple", "augmented20-selected",
           "market-etf__capital-1000000", "three-asset-monthly-reference__capital-1000000"]
    fmt = lambda value, percent=False: "未定义" if value is None else (f"{value:.2%}" if percent else f"{value:.3f}")
    lines = ["# 经济因子同样本净账户比较", "",
        "53个登记账户已核对来源、完整独立账本及原始指标；本汇总不自动采用策略或更换主候选。主候选固定为augmented20-selected。", "",
        "| 账户 | 年化 | 最大回撤 | Sharpe | 实现波动 | 年双边换手 | 最长水下交易日 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for name in ids:
        row = rows[name]
        lines.append(f"| {name} | {fmt(row['annualized_return'], True)} | {fmt(row['maximum_drawdown'], True)} | {fmt(row['sharpe'])} | {fmt(row['annualized_volatility'], True)} | {fmt(row['annualized_turnover'])} | {row['longest_underwater_trading_days']} |")
    lines += ["", "旧16与增补20均在读取标签前确定的同一个common20内重训。比较不使用旧账户5.59%代替本批baseline16。三资产参考报告真实风险，不作事后杠杆调整。", "",
        "全部53项（四主信号、三族及两执行消融、成对成本/延迟/参与率/税场景、六资金档及12个参考）完整保存在case-metrics.csv、fees.csv。各资金档有独立现金、整数股、最低佣金及成交回放；测试上限不等于承诺容量。", "",
        "fees.csv汇总真实成交中的佣金、印花税和过户费；滑点已反映在成交价。分红与送股税按原账本固定预留，不冒充交易费。税0与税20是独立场景，持仓路径可以变化，不能解释为单调财富上下界。", "",
        "32组配对见paired-differences.csv。方向为left减right，其中消融为删除规格减主候选。区间采用同日账户收益差的20/60交易日循环块、2000次、seed20261116；年化日均差与CAGR差分列，不能互称。区间只描述既定回溯账户路径，不包含整套研究选择或多对同时置信，不重新拟合策略。", "",
        "逐年结果完整保留2023—2026（2026截止10月23日）；固定阶段为2023—2024与2025—2026-10-23。阶段按期初实际净值计算，不在阶段第一日丢掉收益，也不继承前阶段高水位。见yearly-returns.csv、stage-metrics.csv。", "",
        "缺失与原值恢复敏感性：not-evaluated。本汇总尚未验收另行X-only覆盖及所用财报版本审计，也未计算原值不可恢复的反事实净账户；不填造财务数值，不把来源暴露计数当收益敏感性。整体研究证据尚不完整，不能据53项过账自动形成资金采用。", "",
        "完整60格因子账本、五case年度预测、原执行输入及53账户均绑定同一计划和已接受输入。实际新跑与续接/复用分别为：" + json.dumps(result["run_counts"], ensure_ascii=False) + "。账户证据摘要见evidence.json，年度模型见annual-models.json。", "",
        "这些结果属于已见历史的时间隔离回溯；不认证全发行人原始vintage。保留全部负结果和未定义指标；未部署模拟盘或真实账户。", ""]
    return "\n".join(lines)


def owns_publication(output):
    if not output.exists():
        return True
    if not output.is_dir() or output.is_symlink():
        return False
    if not any(output.iterdir()):
        return True
    for name in ("manifest.json", "failure.json"):
        path = output / name
        try:
            if path.is_file() and not path.is_symlink() and read(path).get("experiment_id") == "economic-matched16-vs20-net":
                return True
        except (OSError, ValueError, AttributeError):
            pass
    return False


def invalidate(output):
    require(owns_publication(output), "failed output no longer belongs to this experiment")
    if not output.exists():
        output.mkdir(parents=True)
    for name in MANAGED:
        path = output / name
        if path.is_dir():
            shutil.rmtree(path)
        elif path.exists():
            path.unlink()
    write_json(output / "failure.json", dict(experiment_id="economic-matched16-vs20-net",
        status="no-valid-current-summary", reason="input-or-summary-validation-failed"))


def guard_output(output, roots):
    original = Path(output)
    require(not original.is_symlink(), "summary output cannot be symbolic")
    output = original.resolve()
    require(not any(output.is_relative_to(p.resolve()) or p.resolve().is_relative_to(output) for p in roots),
            "summary output overlaps immutable input")
    require(owns_publication(output), "output belongs to another experiment or has no ownership marker")
    require(not output.exists() or {p.name for p in output.iterdir()}.issubset(set(MANAGED) | {"failure.json"}),
            "summary output contains files outside its managed publication")
    return output


def copy_verified(checked, source, target):
    """归档复制品必须等于预检原字节，不能把损坏副本重新封成新SHA。"""
    source, target = Path(source), Path(target)
    expected = checked.files.get(source)
    require(expected is not None and sha(source) == expected, "copy source changed after preflight")
    shutil.copy2(source, target)
    require(sha(target) == expected and sha(source) == expected, "archived copy differs from bound source")
    if not hasattr(checked, "archive_copies"):
        checked.archive_copies = {}
    checked.archive_copies[target] = expected


def summarize(accounts, output, *, prepared, full_diagnostics):
    output = guard_output(output, [Path(accounts), Path(full_diagnostics), *prepared.directories.values()])
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix="." + output.name + "-", dir=output.parent))
    try:
        checked = preflight(accounts, prepared=prepared, full_diagnostics=full_diagnostics)
        full_audit(checked)
        tables = calculate(checked)
        for key, filename in (("metrics", "case-metrics.csv"), ("yearly", "yearly-returns.csv"),
                ("stages", "stage-metrics.csv"), ("fees", "fees.csv"), ("pairs", "paired-differences.csv")):
            pd.DataFrame(tables[key]).to_csv(temporary / filename, index=False, float_format="%.17g")
        scores = read(prepared.directories["scores"] / "summary.json")
        write_json(temporary / "annual-models.json", scores.get("folds", []))
        evidence, omissions = {}, []
        for row in checked.scenarios:
            identity = row["id"]; source = checked.accounts / identity; target = temporary / "accounts" / identity
            target.mkdir(parents=True)
            for name in ("manifest.json", "validation.json"):
                copy_verified(checked, source / name, target / name)
            (target / "raw").mkdir()
            full_raw = row["group"] == "primary" or (row["group"] == "reference"
                and row["arguments"]["capital"] == prepared.plan["cost"]["primary_capital"])
            paths = sorted((source / "raw").iterdir()) if full_raw else [source / "raw/equity.csv.gz"]
            for path in paths:
                if path.stat().st_size > MAX_ARCHIVE_BYTES:
                    omissions.append(dict(path=f"accounts/{identity}/raw/{path.name}", bytes=path.stat().st_size,
                        sha256=sha(path), reason="compressed-file-exceeds25MiB",
                        reproduce="Run the frozen run_economic_matrix.py for this registered scenario; full ledger is retained in the private experiment."))
                else:
                    copy_verified(checked, path, target / "raw" / path.name)
            if checked.records[identity]["reference_reused"]:
                copy_verified(checked, source / "reuse-reference.json", target / "reuse-reference.json")
            evidence[identity] = dict(manifest_sha256=sha(source / "manifest.json"),
                validation_sha256=sha(source / "validation.json"), raw_artifact_sha256=checked.manifests[identity]["raw_artifact_sha256"],
                fresh_full_audit_passed=True, reference_reused=checked.records[identity]["reference_reused"],
                signal_reused=checked.records[identity]["signal_reused"])
        write_json(temporary / "evidence.json", evidence)
        result = dict(experiment_id="economic-matched16-vs20-net", status="valid-economic-account-summary",
            period=prepared.plan["evaluation"], account_count=53, signal_accounts=41, reference_accounts=12,
            plan_sha256=prepared.plan_sha256, accepted_model_input=prepared.plan["accepted_full_input"],
            execution_source_window_sha256=prepared.sources, input_versions=prepared.versions,
            full_diagnostics_manifest_sha256=sha(Path(full_diagnostics) / "manifest.json"),
            full_diagnostics_ledger_sha256=sha(Path(full_diagnostics) / "raw/trial-ledger.json"),
            reporting_contract=checked.reporting, run_counts=checked.counts, paired_count=len(tables["pairs"]),
            annual_model_audit_count=len(scores["folds"]),
            all53_fresh_full_audits_passed=True, all_raw_metrics_recomputed=True,
            archive_scope="All53 manifests/audits/equity; full raw for four primary signals and primary-capital two references, except explicit compressed oversize omissions.",
            archive_omissions=omissions,
            missingness_reconstruction_status="not-evaluated", overall_research_evidence_complete=False,
            capital_decision="separate-assessment-required", primary_candidate="augmented20-selected", adoption=False, deployment=False)
        (temporary / "report.md").write_text(render_report(result, tables))
        result["artifacts_sha256"] = {p.relative_to(temporary).as_posix(): sha(p)
            for p in sorted(temporary.rglob("*")) if p.is_file()}
        write_local_result_manifest(temporary, result, source_paths=[ROOT / name for name in REQUIRED_SOURCES], repo_root=ROOT)
        unchanged(checked)
        require(all(path.is_file() and sha(path) == expected for path, expected in checked.archive_copies.items()),
                "archived copy changed before publication")
        guard_output(output, [Path(accounts), Path(full_diagnostics), *prepared.directories.values()])
        # The published directory appears only after all reports and evidence have passed.
        if output.exists():
            shutil.rmtree(output)
        os.replace(temporary, output)
        return read(output / "manifest.json")
    except Exception:
        if owns_publication(output):
            invalidate(output)
        raise
    finally:
        if temporary.exists():
            shutil.rmtree(temporary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--execute", action="store_true")
    mode.add_argument("--check-inputs", action="store_true")
    base = ACCOUNTS.data_path("quant-research/experiments/factor-research")
    parser.add_argument("--plan", type=Path, default=HERE / "economic-net-plan.json")
    parser.add_argument("--accounts", type=Path, default=base / "economic-accounts")
    parser.add_argument("--scores", type=Path, default=base / "economic-matched-scores")
    parser.add_argument("--trading-input", type=Path, default=base / "trading-inputs")
    parser.add_argument("--benchmark", type=Path, default=base / "benchmark-inputs")
    parser.add_argument("--full-diagnostics", type=Path, default=base / "economic-full-diagnostics")
    parser.add_argument("--output", type=Path, default=base / "economic-summary")
    args = parser.parse_args()
    if not args.execute and not args.check_inputs:
        plan = read(args.plan); reporting_contract(plan)
        print(json.dumps(dict(status="plan-only", registered_entries=len(ACCOUNTS.registered_specs(plan)),
            paired_comparisons=32, account_csv_read=False, target_values_read=False, adoption=False)))
        return
    if args.execute:
        guard_output(args.output, [args.accounts, args.full_diagnostics, args.scores, args.trading_input, args.benchmark])
    try:
        prepared = ACCOUNTS.prepare_inputs(plan_path=args.plan, trading_dir=args.trading_input,
            scores_dir=args.scores, benchmark_dir=args.benchmark)
    except Exception:
        if args.execute and owns_publication(args.output):
            invalidate(args.output)
        raise
    if args.check_inputs:
        checked = preflight(args.accounts, prepared=prepared, full_diagnostics=args.full_diagnostics)
        print(json.dumps(dict(status="full53-metadata-checked", account_csv_read=False, run_counts=checked.counts)))
    else:
        result = summarize(args.accounts, args.output, prepared=prepared, full_diagnostics=args.full_diagnostics)
        print(json.dumps({k: result[k] for k in ("status", "account_count", "adoption", "overall_research_evidence_complete")}))


if __name__ == "__main__":
    main()
