"""经济53账户汇总只用合成账户；先全组验身份，再读取财富和配对。"""

import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest


ROOT = Path(__file__).resolve().parents[1]


def module():
    path = ROOT / "studies/factor-research/summarize_economic_accounts.py"
    spec = importlib.util.spec_from_file_location("economic_summary_test", path)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


def write(m, path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    m.write_json(path, value)


def fixture(m, tmp_path, monkeypatch, *, reused=False):
    plan = json.loads((m.HERE / "economic-net-plan.json").read_text())
    sources = {name: m.sha(m.ROOT / name) for name in m.REQUIRED_SOURCES}
    plan["accepted_full_input"] = {"initial": {"run_signature": "synthetic-old"},
                                   "economic": {"run_signature": "synthetic-new"}}
    plan["source_freeze"] = {"algorithm_sources": sources, "diagnostic_bindings": {"synthetic": "bound"}}
    plan_path = tmp_path / "plan.json"
    write(m, plan_path, plan)
    dates = pd.DatetimeIndex(["2023-01-03", "2023-01-04", "2025-01-02", "2025-01-03"])
    scores = tmp_path / "scores"
    folds = [dict(case_id=case, year=year, selected_learning_model=None, selection_status="not-identifiable",
        representatives=[], signs={}, fit_audit={}, released_learning={"model_id": None}, outer_targets_scored=False)
        for year in range(2023, 2027) for case in m.ACCOUNTS.SCORES.CASES]
    write(m, scores / "summary.json", dict(folds=folds))
    (scores / "pre-y-eligibility.parquet").write_bytes(b"synthetic X grid only")
    write(m, scores / "pre-y.json", dict(target_values_read=False, requested_rows=4, common20_rows=4,
        accepted_input=plan["accepted_full_input"], eligibility_sha256=m.sha(scores / "pre-y-eligibility.parquet")))
    versions = {"scores_summary_sha256": m.sha(scores / "summary.json"),
                "benchmark_summary_sha256": "synthetic-benchmark", "execution_artifacts": {"benchmark": {}}}
    loaded = {"scores": {name: name + "-sha" for name in m.ACCOUNTS.SCORES.CASES}}
    prepared = SimpleNamespace(plan=plan, plan_path=plan_path, plan_sha256=m.sha(plan_path),
        sources=sources, versions=versions, loaded_artifact_sha256=loaded, calendar=dates,
        benchmark_calendar=dates, predictions={"baseline16": pd.DataFrame({"forecast_date": dates})},
        directories={"scores": scores}, artifacts={})
    monkeypatch.setattr(m.ACCOUNTS, "verify_prepared", lambda _: None)
    prefix = json.loads((m.HERE / "results/2026-11-16__economic-four-prefix__training-development/raw/trial-ledger.json").read_text())
    development = json.loads((m.HERE / "economic-development-plan.json").read_text())
    ledger = m.FULL.LEGACY.trial_ledger(development)
    original = {row["trial_id"]: row for row in prefix}
    for row in ledger:
        if original[row["trial_id"]]["execution_status"] != "not-run":
            row.update(original[row["trial_id"]])
        else:
            row.update(execution_status="executed-inference-undefined", p_value=None, by_q=None)
    adjusted = m.FULL.adjust_complete_ledger(ledger, development)
    full = tmp_path / "full-diagnostics"
    write(m, full / "raw/trial-ledger.json", adjusted["ledger"])
    for stage in m.FULL.STAGES:
        for name in ("per-date.csv", "estimates.csv", "coverage.json"):
            path = full / "raw" / stage / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("{}\n" if name.endswith(".json") else "synthetic-only\n")
    (full / "pre-y-eligibility.parquet").write_bytes(b"synthetic diagnostic X grid only")
    write(m, full / "pre-y.json", dict(target_values_read=False, requested_cells=4, common20_cells=4,
        plan_sha256=prepared.plan_sha256, eligibility_sha256=m.sha(full / "pre-y-eligibility.parquet")))
    full_meta = {key: value for key, value in adjusted.items() if key != "ledger"}
    full_meta.update(experiment_id=development["experiment_id"], plan_sha256=prepared.plan_sha256,
        stages_executed_this_run=list(m.FULL.STAGES), accepted_model_input=plan["accepted_full_input"],
        execution_source_window_sha256=sources, fixed_prefix_provenance=plan["source_freeze"]["diagnostic_bindings"],
        by_q_artifact="raw/trial-ledger.json", pre_y_eligibility_sha256=m.sha(full / "pre-y-eligibility.parquet"))
    write(m, full / "manifest.json", full_meta)
    release = SimpleNamespace(development=development, prefix_ledger=prefix)
    monkeypatch.setattr(m.FULL, "load_release", lambda _: release)
    accounts = tmp_path / "accounts"
    scenario_rows = m.ACCOUNTS.registered_specs(plan)
    records = []
    validator = m.ACCOUNTS.native_modules()[1]
    for scenario in scenario_rows:
        folder = accounts / scenario["id"]
        raw = folder / "raw"
        raw.mkdir(parents=True)
        spec, parameters, _ = m.ACCOUNTS.parameters_for(scenario["case"], prepared, **scenario["arguments"])
        initial = parameters["initial_cash"]
        returns = np.array([.01, -.01, -.02, .03]) + (.001 if scenario["case"].startswith("augmented20") else 0.)
        values = initial * np.cumprod(1 + returns)
        equity = pd.DataFrame(dict(trade_date=dates, total_value=values, daily_return=returns,
            cash=values * .2, cash_ratio=.2, positions_value=values * .8, receivables=0.))
        trades = pd.DataFrame(dict(trade_date=[dates[0]], gross_value=[initial * .8], commission=[5.],
            stamp_tax=[0.], transfer_fee=[.1]))
        holdings = pd.DataFrame(dict(trade_date=dates, symbol="SYNTHETIC", shares=100,
            market_value=values * .8))
        for name in m.SIGNAL_RAW:
            frame = {"equity": equity, "trades": trades, "holdings": holdings}.get(name, pd.DataFrame({"synthetic": []}))
            frame.to_csv(raw / (name + ".csv.gz"), index=False)
        metrics = validator._metrics(values, initial, trades, dates)
        metrics.update(annualized_turnover=metrics["turnover"] * 250 / len(dates),
                       average_cash_ratio=.2, maximum_cash_ratio=.2)
        validation = dict(all_passed=True, scope="full-ledger", reported_metrics_checked=True)
        write(m, folder / "validation.json", validation)
        manifest = dict(status="passed-independent-economic-account", case=scenario["case"], parameters=parameters,
            plan_sha256=prepared.plan_sha256, accepted_model_input=plan["accepted_full_input"], input_versions=versions,
            execution_source_window_sha256=sources, loaded_artifact_sha256=loaded, matrix_scenario=scenario,
            validation_sha256=m.sha(folder / "validation.json"),
            raw_artifact_sha256={p.name: m.sha(p) for p in raw.iterdir()}, metrics=metrics, adoption=False,
            source=m.local_code_source([m.ROOT / name for name in m.ACCOUNTS.REQUIRED_SOURCES], repo_root=m.ROOT))
        is_ref = scenario["group"] == "reference"
        if is_ref:
            manifest["reference_binding"] = m.ACCOUNTS.reference_binding(scenario["case"], prepared, parameters, dates)
            # References deliberately carry another model identity; execution binding still matches.
            manifest["accepted_model_input"] = {"historical-reference": True}
            manifest["input_versions"] = {"different-score-model": True}
        else:
            manifest.update(score_case=spec["score_case"], score_column=spec["score_column"],
                outer_predictions_sha256=loaded["scores"][spec["score_case"]])
        record = dict(scenario, status=manifest["status"], reference_reused=bool(reused and is_ref), signal_reused=False)
        if reused and is_ref:
            manifest.update(reference_reused=True, original_manifest_sha256="original-" + scenario["id"],
                            original_source=manifest["source"], reuse_verifier_source_sha256=m.sha(m.HERE / "run_economic_accounts.py"))
            write(m, folder / "reuse-reference.json", dict(original_manifest_sha256=manifest["original_manifest_sha256"],
                original_source=manifest["original_source"], raw_directory="raw", raw_artifact_sha256=manifest["raw_artifact_sha256"],
                verifier_source_sha256=manifest["reuse_verifier_source_sha256"]))
            record.update(original_manifest_sha256=manifest["original_manifest_sha256"], original_source=manifest["original_source"])
        write(m, folder / "manifest.json", manifest)
        records.append(record)
    matrix = dict(status="completed-selected-registered-accounts", plan_sha256=prepared.plan_sha256,
        scenarios=records, new_signal_runs=41, reused_signal_accounts=0,
        new_reference_runs=0 if reused else 12, reused_reference_accounts=12 if reused else 0,
        all_passed=True, full_registered_matrix_complete=True, adoption=False)
    write(m, accounts / "matrix-summary.json", matrix)
    monkeypatch.setattr(m.ACCOUNTS, "try_signal", lambda folder, *a, **k: json.loads((folder / "manifest.json").read_text()))
    monkeypatch.setattr(m.ACCOUNTS, "try_reference", lambda folder, *a, **k: json.loads((folder / "manifest.json").read_text()))
    return prepared, accounts, full


def test_reporting_contract_has_exact_32_pairs_and_fixed_historical_stages():
    m = module()
    plan = json.loads((m.HERE / "economic-net-plan.json").read_text())
    contract = m.reporting_contract(plan)
    assert len(contract["pairs"]) == 32
    assert contract["pairs"] == m.expected_pairs(plan)
    assert all("__capital-1000000" in row["right"] for row in contract["pairs"] if row["kind"] == "primary-reference")
    contract["pairs"] = contract["pairs"][:-1]
    with pytest.raises(ValueError, match="reporting"):
        m.reporting_contract(plan)


@pytest.mark.parametrize("damage", ["missing", "duplicate", "scenario", "source", "validation", "raw", "full-input", "reuse-proof"])
def test_preflight_rejects_incomplete_or_substituted_evidence_before_csv(tmp_path, monkeypatch, damage):
    m = module()
    prepared, accounts, full = fixture(m, tmp_path, monkeypatch, reused=damage == "reuse-proof")
    row = m.ACCOUNTS.registered_specs(prepared.plan)[0]
    if damage in {"missing", "duplicate"}:
        path = accounts / "matrix-summary.json"
        value = json.loads(path.read_text())
        value["scenarios"] = value["scenarios"][:-1] if damage == "missing" else value["scenarios"] + value["scenarios"][:1]
        write(m, path, value)
    elif damage == "validation":
        path = accounts / row["id"] / "validation.json"
        path.write_text(path.read_text() + "\n")
    elif damage == "raw":
        path = accounts / row["id"] / "raw/equity.csv.gz"
        path.write_bytes(path.read_bytes() + b"changed")
    elif damage == "full-input":
        path = full / "manifest.json"; value = json.loads(path.read_text())
        value["accepted_model_input"] = {"substitute": True}; write(m, path, value)
    elif damage == "reuse-proof":
        row = next(r for r in m.ACCOUNTS.registered_specs(prepared.plan) if r["group"] == "reference")
        (accounts / row["id"] / "reuse-reference.json").unlink()
    else:
        path = accounts / row["id"] / "manifest.json"; value = json.loads(path.read_text())
        value["matrix_scenario" if damage == "scenario" else "execution_source_window_sha256"] = {"substitute": True}
        write(m, path, value)
    monkeypatch.setattr(m.pd, "read_csv", lambda *a, **k: pytest.fail("preflight cannot read account wealth"))
    with pytest.raises(ValueError):
        m.preflight(accounts, prepared=prepared, full_diagnostics=full)


def test_preflight_accepts_references_without_model_specific_identity_and_counts_actual_reuse(tmp_path, monkeypatch):
    m = module(); prepared, accounts, full = fixture(m, tmp_path, monkeypatch, reused=True)
    monkeypatch.setattr(m.pd, "read_csv", lambda *a, **k: pytest.fail("preflight cannot read account wealth"))
    checked = m.preflight(accounts, prepared=prepared, full_diagnostics=full)
    assert checked.counts == dict(new_signal_runs=41, reused_signal_accounts=0, new_reference_runs=0, reused_reference_accounts=12)


@pytest.mark.parametrize("damage", ["scores-missing", "scores-input", "scores-sha", "diagnostic-plan", "diagnostic-sha"])
def test_pre_y_sources_are_bound_before_csv_read(tmp_path, monkeypatch, damage):
    m = module(); prepared, accounts, full = fixture(m, tmp_path, monkeypatch)
    if damage.startswith("scores"):
        path = prepared.directories["scores"] / "pre-y.json"
        if damage == "scores-missing":
            path.unlink()
        else:
            value = json.loads(path.read_text())
            value["accepted_input" if damage == "scores-input" else "eligibility_sha256"] = {} if damage == "scores-input" else "0" * 64
            write(m, path, value)
    elif damage == "diagnostic-plan":
        path = full / "pre-y.json"; value = json.loads(path.read_text()); value["plan_sha256"] = "0" * 64; write(m, path, value)
    else:
        path = full / "pre-y-eligibility.parquet"; path.write_bytes(b"changed-grid")
    monkeypatch.setattr(m.pd, "read_csv", lambda *a, **k: pytest.fail("pre-Y checks precede account CSV"))
    with pytest.raises(ValueError):
        m.preflight(accounts, prepared=prepared, full_diagnostics=full)


def test_missing_required_full_stage_raw_is_rejected_before_account_csv(tmp_path, monkeypatch):
    m = module(); prepared, accounts, full = fixture(m, tmp_path, monkeypatch)
    (full / "raw/full-outer-retrospective/per-date.csv").unlink()
    monkeypatch.setattr(m.pd, "read_csv", lambda *a, **k: pytest.fail("missing diagnostic raw precedes account CSV"))
    with pytest.raises(ValueError, match="evidence file missing"):
        m.preflight(accounts, prepared=prepared, full_diagnostics=full)


@pytest.mark.parametrize("damage", ["missing", "duplicate", "no-audit"])
def test_model_audit_requires_all_twenty_unique_case_years(tmp_path, monkeypatch, damage):
    m = module(); prepared, accounts, full = fixture(m, tmp_path, monkeypatch)
    path = prepared.directories["scores"] / "summary.json"
    summary = json.loads(path.read_text())
    if damage == "missing":
        summary["folds"] = summary["folds"][:-1]
    elif damage == "duplicate":
        summary["folds"][-1] = summary["folds"][0]
    else:
        del summary["folds"][0]["released_learning"]
    write(m, path, summary)
    prepared.versions["scores_summary_sha256"] = m.sha(path)
    monkeypatch.setattr(m.pd, "read_csv", lambda *a, **k: pytest.fail("missing model audit precedes account CSV"))
    with pytest.raises(ValueError, match="model audit"):
        m.preflight(accounts, prepared=prepared, full_diagnostics=full)


def test_summary_recomputes_raw_metrics_pairs_stages_and_keeps_evidence_incomplete(tmp_path, monkeypatch):
    m = module(); prepared, accounts, full = fixture(m, tmp_path, monkeypatch)
    result = m.summarize(accounts, tmp_path / "summary", prepared=prepared, full_diagnostics=full)
    assert result["account_count"] == 53 and result["status"] == "valid-economic-account-summary"
    assert result["annual_model_audit_count"] == 20
    assert result["missingness_reconstruction_status"] == "not-evaluated"
    assert result["overall_research_evidence_complete"] is False and result["adoption"] is False
    pairs = pd.read_csv(tmp_path / "summary/paired-differences.csv")
    first = pairs.loc[pairs.left.eq("augmented20-selected") & pairs.right.eq("baseline16-selected")].iloc[0]
    assert len(pairs) == 32 and first.annual_mean_daily_return_difference == pytest.approx(.25)
    assert first.cagr_difference != pytest.approx(first.annual_mean_daily_return_difference)
    assert len(pd.read_csv(tmp_path / "summary/stage-metrics.csv")) == 106
    assert len(pd.read_csv(tmp_path / "summary/yearly-returns.csv")) == 212
    assert (tmp_path / "summary/accounts/augmented20-selected/raw/cash.csv.gz").is_file()
    assert (tmp_path / "summary/accounts/market-etf__capital-1000000/raw/cash.csv.gz").is_file()
    assert not (tmp_path / "summary/accounts/augmented20-selected__delay-1/raw/cash.csv.gz").exists()


@pytest.mark.parametrize("damage", ["metric", "calendar"])
def test_metric_tampering_and_calendar_gap_fail_without_published_result(tmp_path, monkeypatch, damage):
    m = module(); prepared, accounts, full = fixture(m, tmp_path, monkeypatch)
    row = m.ACCOUNTS.registered_specs(prepared.plan)[0]; path = accounts / row["id"] / "manifest.json"
    value = json.loads(path.read_text())
    if damage == "metric":
        value["metrics"]["annualized_return"] += .5
    else:
        raw = path.parent / "raw/equity.csv.gz"
        pd.read_csv(raw).iloc[:-1].to_csv(raw, index=False)
        value["raw_artifact_sha256"][raw.name] = m.sha(raw)
    write(m, path, value)
    with pytest.raises(ValueError, match=damage):
        m.summarize(accounts, tmp_path / "summary", prepared=prepared, full_diagnostics=full)
    assert not (tmp_path / "summary/manifest.json").exists()
    assert not (tmp_path / "summary/report.md").exists()
    assert json.loads((tmp_path / "summary/failure.json").read_text())["status"] == "no-valid-current-summary"


def test_changed_after_preflight_is_rejected_and_old_summary_is_invalidated(tmp_path, monkeypatch):
    m = module(); prepared, accounts, full = fixture(m, tmp_path, monkeypatch)
    out = tmp_path / "summary"
    m.summarize(accounts, out, prepared=prepared, full_diagnostics=full)
    original = m.full_audit
    def mutate(checked):
        result = original(checked)
        path = accounts / "baseline16-simple/raw/equity.csv.gz"
        path.write_bytes(path.read_bytes() + b"drift")
        return result
    monkeypatch.setattr(m, "full_audit", mutate)
    with pytest.raises(ValueError, match="changed"):
        m.summarize(accounts, out, prepared=prepared, full_diagnostics=full)
    assert not (out / "manifest.json").exists() and not (out / "report.md").exists()


def test_foreign_nonempty_output_is_never_replaced_or_cleaned(tmp_path, monkeypatch):
    m = module(); prepared, accounts, full = fixture(m, tmp_path, monkeypatch)
    out = tmp_path / "foreign"; out.mkdir()
    (out / "report.md").write_text("another task owns this report")
    before = (out / "report.md").read_bytes()
    with pytest.raises(ValueError, match="ownership"):
        m.summarize(accounts, out, prepared=prepared, full_diagnostics=full)
    assert (out / "report.md").read_bytes() == before
    assert not (out / "failure.json").exists()


def test_last_reference_full_audit_failure_precedes_any_metric_csv_read(tmp_path, monkeypatch):
    m = module(); prepared, accounts, full = fixture(m, tmp_path, monkeypatch)
    original = m.ACCOUNTS.try_reference
    def reject_last(folder, name, **kwargs):
        if name == "three-asset-monthly-reference" and kwargs["capital"] == 30000000:
            return None
        return original(folder, name, **kwargs)
    monkeypatch.setattr(m.ACCOUNTS, "try_reference", reject_last)
    monkeypatch.setattr(m.pd, "read_csv", lambda *a, **k: pytest.fail("all full audits must finish before calculation"))
    with pytest.raises(ValueError, match="fresh full account audit"):
        m.summarize(accounts, tmp_path / "summary", prepared=prepared, full_diagnostics=full)
    assert not (tmp_path / "summary/manifest.json").exists()


@pytest.mark.parametrize("when", ["immediate", "later-copy"])
def test_corrupted_archive_copy_cannot_be_resealed_as_valid(tmp_path, monkeypatch, when):
    m = module(); prepared, accounts, full = fixture(m, tmp_path, monkeypatch, reused=True)
    original = m.shutil.copy2
    targets = []
    def corrupt(source, target, *args, **kwargs):
        result = original(source, target, *args, **kwargs)
        target = Path(target)
        targets.append(target)
        damaged = target if when == "immediate" else targets[0] if len(targets) == 2 else None
        if damaged is not None:
            damaged.write_bytes(damaged.read_bytes() + b"archive-copy-corruption")
        return result
    monkeypatch.setattr(m.shutil, "copy2", corrupt)
    with pytest.raises(ValueError, match="archived copy"):
        m.summarize(accounts, tmp_path / "summary", prepared=prepared, full_diagnostics=full)
    assert not (tmp_path / "summary/manifest.json").exists()
    assert not (tmp_path / "summary/accounts").exists()


def test_cli_input_failure_invalidates_only_owned_previous_publication(tmp_path, monkeypatch):
    import sys
    m = module(); out = tmp_path / "owned"
    write(m, out / "manifest.json", dict(experiment_id="economic-matched16-vs20-net"))
    (out / "report.md").write_text("previous publication")
    monkeypatch.setattr(sys, "argv", ["summary", "--execute", "--output", str(out)])
    def fail(**kwargs):
        raise ValueError("synthetic input binding failure")
    monkeypatch.setattr(m.ACCOUNTS, "prepare_inputs", fail)
    with pytest.raises(ValueError, match="input binding"):
        m.main()
    assert not (out / "manifest.json").exists() and not (out / "report.md").exists()
    assert json.loads((out / "failure.json").read_text())["experiment_id"] == "economic-matched16-vs20-net"


def test_pair_calendar_mismatch_and_undefined_small_samples_are_not_filled():
    m = module(); left = pd.DataFrame(dict(trade_date=["2023-01-03"], daily_return=[0.]))
    right = left.assign(trade_date="2023-01-04")
    with pytest.raises(ValueError, match="calendar"):
        m.paired_difference(left, right, {})
    assert m.interval([.1], 20) is None
    assert m.interval([0., 0.], 20) == [0., 0.]


def test_stage_uses_actual_previous_nav_and_tiny_samples_keep_undefined_volatility():
    m = module(); validator = m.ACCOUNTS.native_modules()[1]
    equity = pd.DataFrame(dict(trade_date=["2023-12-29", "2025-01-02", "2025-01-03"],
        total_value=[200., 180., 198.], daily_return=[1., -.1, .1], cash=[20., 18., 19.8]))
    trades = pd.DataFrame(dict(trade_date=["2023-12-29"], gross_value=[0.]))
    out = m.period_metrics(equity, trades, 100., "2025-01-01", "2025-12-31", validator)
    assert out["total_return"] == pytest.approx(-.01)
    assert out["maximum_drawdown"] == pytest.approx(.1)
    assert out["longest_underwater_trading_days"] == 2
    tiny = m.period_metrics(equity, trades, 100., "2025-01-03", "2025-01-03", validator)
    assert tiny["sharpe"] is None and tiny["annualized_volatility"] is None
    assert m.period_metrics(equity, trades, 100., "2024-01-01", "2024-12-31", validator)["status"] == "undefined-no-sessions"


def test_default_is_plan_only_and_does_not_read_accounts(monkeypatch, capsys):
    import sys
    m = module(); monkeypatch.setattr(sys, "argv", ["summary"])
    monkeypatch.setattr(m, "preflight", lambda *a, **k: pytest.fail("default must not read accounts"))
    m.main()
    value = json.loads(capsys.readouterr().out)
    assert value["account_csv_read"] is False and value["registered_entries"] == 53
