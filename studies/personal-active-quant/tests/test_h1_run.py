"""H1 离线运行器：合成缓存与替身账户，不读取真实收益。"""

import hashlib
import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest


PATH = Path(__file__).resolve().parents[1] / "h1_run.py"
SYMBOL = "600519.SH"


@pytest.fixture
def runner():
    spec = importlib.util.spec_from_file_location("personal_h1_runner_test", PATH)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def request(directory, api, rows=(), *, start="20140101", end="20261023", kind=None, status=None):
    params = dict(ts_code=SYMBOL, start_date=start, end_date=end)
    if api == "income":
        params["report_type"] = kind or "1"
    fields = list(rows[0]) if rows else ["ts_code", "ann_date", "end_date"]
    value = dict(api_name=api, params=params, status=status or ("success" if rows else "empty"),
                 response_fields=fields, items=[[r.get(k) for k in fields] for r in rows],
                 fetched_at_utc="2026-11-14T00:00:00Z")
    name = hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest() + ".json"
    (directory / name).write_text(json.dumps(value))
    return value


@pytest.fixture
def cache(tmp_path):
    request(tmp_path, "income", kind="1")
    request(tmp_path, "income", kind="4")
    request(tmp_path, "forecast")
    request(tmp_path, "express")
    return tmp_path


def review():
    return dict(original_mapping_checked=True, scope_coverage_checked=True,
                earlier_disclosures_checked=True, symbols=[SYMBOL], known_exclusions=[],
                limitations=["B-grade retrospective supplier history"], allow_express_parent_mapping=False)


def test_cache_projects_minimum_fields_keeps_versions_and_deduplicates_overlap(runner, cache):
    rows = [dict(ts_code=SYMBOL, ann_date="20240420", f_ann_date="20240420", end_date="20240331",
                 report_type="1", update_flag="0", n_income_attr_p=100, huge_unused_field="x" * 10000)]
    request(cache, "income", rows)
    repeated = dict(rows[0], n_income_attr_p=100.0)
    request(cache, "income", [repeated], start="20240101", end="20241231")
    request(cache, "income", [dict(rows[0], n_income_attr_p=200)], start="20240401", end="20240430")
    out = runner.load_financial_cache(cache, [SYMBOL])
    assert len(out["income"]) == 2
    assert {r["n_income_attr_p"] for r in out["income"]} == {100, 200}
    assert all("huge_unused_field" not in r for r in out["income"])
    assert out["audit"]["duplicate_rows"] == 1
    assert out["audit"]["request_scope_complete"]
    assert not out["audit"]["provider_history_proven"]
    assert "token" not in json.dumps(out)


def test_truncated_parent_is_covered_only_by_complete_child_intervals(runner, tmp_path):
    for api, kind in [("income", "1"), ("income", "4"), ("forecast", None), ("express", None)]:
        request(tmp_path, api, kind=kind, status="potential_truncation")
        request(tmp_path, api, kind=kind, start="20140101", end="20191231")
        request(tmp_path, api, kind=kind, start="20200101", end="20261023")
    assert runner.load_financial_cache(tmp_path, [SYMBOL])["audit"]["request_scope_complete"]
    for path in tmp_path.glob("*.json"):
        payload = json.loads(path.read_text())
        if payload["api_name"] == "express" and payload["params"]["start_date"] == "20200101":
            path.unlink()
    audit = runner.load_financial_cache(tmp_path, [SYMBOL])["audit"]
    assert not audit["request_scope_complete"]
    assert audit["coverage_gaps"][0]["api_name"] == "express"


def test_failed_or_missing_scopes_never_become_empty_success(runner, tmp_path):
    request(tmp_path, "income", kind="1", status="network_error")
    audit = runner.load_financial_cache(tmp_path, [SYMBOL])["audit"]
    assert not audit["request_scope_complete"] and len(audit["coverage_gaps"]) == 4
    assert audit["request_status_counts"] == {"network_error": 1}


def test_review_gate_precedes_market_load_and_rejects_scope_mismatch(runner, cache, monkeypatch):
    monkeypatch.setattr(runner.MARKET, "load_market_inputs", lambda **kw: pytest.fail("unapproved market load"))
    bad = review()
    bad["earlier_disclosures_checked"] = False
    with pytest.raises(ValueError, match="earlier_disclosures_checked"):
        runner.prepare_inputs(cache, bad)
    bad = review()
    bad["symbols"] = ["002415.SZ"]
    with pytest.raises(ValueError, match="coverage"):
        runner.prepare_inputs(cache, bad)


def test_case_registry_is_fixed_168_labels_all_twenty_controls_in_every_spec(runner):
    cases = runner.case_registry()
    assert len(cases) == 168 and len({c["case_id"] for c in cases}) == 168
    by_spec = {}
    for case in cases:
        by_spec.setdefault(case["spec"], []).append(case)
    assert set(by_spec) == {"base", "delay2", "delay5", "doublecost", "age40", "age80", "capital200k", "capital2m"}
    assert all(len(rows) == 21 and sum(c["role"] == "control" for c in rows) == 20 for rows in by_spec.values())
    assert {c["slippage"] for c in cases if c["spec"] == "base"} == {.002}
    assert {c["slippage"] for c in cases if c["spec"] == "doublecost"} == {.004}


def test_schedule_fingerprint_includes_weights_dates_and_all_account_parameters(runner):
    a = [dict(execution_date="2024-01-08", observation_date="2024-01-07", weights={"SH600519": .1})]
    same = [dict(weights={"SH600519": .1}, observation_date=pd.Timestamp("2024-01-07"), execution_date=pd.Timestamp("2024-01-08"))]
    case = runner.case_registry()[0]
    assert runner.account_fingerprint(a, case) == runner.account_fingerprint(same, case)
    assert runner.account_fingerprint(a, case) != runner.account_fingerprint(a, dict(case, initial_cash=200000))
    assert runner.account_fingerprint(a, case) != runner.account_fingerprint([dict(a[0], weights={"SH600519": .2})], case)


def fake_account(bars, calendar, schedule, actions, **kwargs):
    dates = pd.DatetimeIndex(calendar)
    nav = np.full(len(dates), kwargs["initial_cash"])
    equity = pd.DataFrame(dict(trade_date=dates, total_value=nav, daily_return=0., cash=nav,
                               positions_value=0., receivables=0., cash_ratio=1.))
    return dict(equity=equity, trades=pd.DataFrame(columns=["trade_date", "symbol", "filled_shares", "gross_value"]),
                holdings=pd.DataFrame(columns=["trade_date", "symbol", "shares"]),
                orders=pd.DataFrame(), cash=pd.DataFrame(), actions=pd.DataFrame(),
                receivables=pd.DataFrame(columns=["claim_kind", "tax_amount", "ex_date"]),
                plans=pd.DataFrame(), lifecycle=pd.DataFrame(), metrics={})


def patch_pipeline(runner, monkeypatch):
    dates = pd.to_datetime(["2024-01-08", "2024-01-09", "2024-01-10"])
    market = SimpleNamespace(calendar=dates, bars=pd.DataFrame(), corporate_actions=pd.DataFrame(),
                             lifecycle_events=pd.DataFrame(), audit={})
    schedule = pd.DataFrame([dict(execution_date=dates[0], observation_date=dates[0] - pd.Timedelta(days=1), weights={})])
    monkeypatch.setattr(runner, "prepare_inputs", lambda *a, **k: dict(market=market, events=[], history=None,
        signal_calendar=dates, financial_audit={}, review=review()))
    monkeypatch.setattr(runner.PORTFOLIO, "build_schedules", lambda *a, **k: SimpleNamespace(
        primary=schedule.copy(), controls={s: schedule.copy() for s in range(20261114, 20261134)},
        audit={"confirmation_ready": True, "effective_distinct_controls": 1},
        selections=pd.DataFrame(), event_catalog=pd.DataFrame()))
    monkeypatch.setattr(runner.MARKET, "audit_executed_quote_validity", lambda *a: pd.DataFrame())
    monkeypatch.setattr(runner.MARKET, "audit_held_lifecycle_events", lambda *a: pd.DataFrame())
    calls = []
    def account(*args, **kwargs):
        assert kwargs["asset_type"] == "stock" and kwargs["cash_dividend_tax"] == .2
        calls.append(kwargs)
        return fake_account(*args, **kwargs)
    monkeypatch.setattr(runner.ACCOUNT, "run_account", account)
    return calls


def test_large_ledger_export_preserves_csv_bytes(runner, tmp_path):
    import gzip

    directory = tmp_path / "raw" / "account"
    directory.mkdir(parents=True)
    original = b"date,cash\n" + b"2018-01-02,1000000\n" * 5000
    table = directory / "equity.csv"
    table.write_bytes(original)
    runner.compress_ledger_tables(tmp_path)
    assert not table.exists()
    assert gzip.decompress(table.with_suffix(".csv.gz").read_bytes()) == original


def test_runner_reuses_identical_accounts_and_publishes_all_labels(runner, tmp_path, monkeypatch):
    calls = patch_pipeline(runner, monkeypatch)
    result = runner.run_study(tmp_path / "unused", review(), output=tmp_path / "result")
    assert result["status"] == "completed" and result["case_labels"] == 168
    assert len(calls) == 4  # 同空目标下仅基准/双成本/两个资金档账户参数不同。
    summary = pd.read_csv(tmp_path / "result" / "case-summary.csv")
    assert len(summary) == 168
    assert summary.cost_commission_cny.eq(0).all() and "cost_stock_bonus_tax_cny" in summary
    cases = json.loads((tmp_path / "result" / "analysis.json").read_text())["cases"]
    assert len(cases) == 168 and all("cost_summary" in case for case in cases)
    assert len(list((tmp_path / "result" / "raw").glob("*/equity.csv"))) == 4
    manifest = json.loads((tmp_path / "result" / "manifest.json").read_text())
    assert manifest["source"]["kind"] == "local-reference"
    primary = manifest["full_account_ids"][0]
    assert (tmp_path / "result" / "raw" / primary / "cash.csv").exists()
    assert len(list((tmp_path / "result" / "raw").glob("*/cash.csv"))) == 1


def test_runner_keeps_fixed_first_control_full_book_for_independent_execution_audit(runner, tmp_path, monkeypatch):
    patch_pipeline(runner, monkeypatch)
    build = runner.PORTFOLIO.build_schedules
    def distinct_control(*args, **kwargs):
        bundle = build(*args, **kwargs)
        for frame in bundle.controls.values():
            frame.at[0, "weights"] = {"SH600001": .1}
        return bundle
    monkeypatch.setattr(runner.PORTFOLIO, "build_schedules", distinct_control)
    target = tmp_path / "result"
    assert runner.run_study(tmp_path, review(), output=target)["status"] == "completed"
    registry = json.loads((target / "registry.json").read_text())
    fixed = [next(c["account_id"] for c in registry if c["case_id"] == name)
             for name in ("base__primary", "base__control__20261114")]
    assert len(set(fixed)) == 2
    manifest = json.loads((target / "manifest.json").read_text())
    assert manifest["full_account_ids"] == fixed
    assert all((target / "raw" / account_id / "holdings.csv").exists() for account_id in fixed)
    assert len(list((target / "raw").glob("*/cash.csv"))) == 2


def test_checkpoint_resume_matches_uninterrupted_economic_exports(runner, tmp_path, monkeypatch):
    calls = patch_pipeline(runner, monkeypatch)
    baseline = tmp_path / "baseline"
    assert runner.run_study(tmp_path, review(), output=baseline)["status"] == "completed"
    original = runner.ACCOUNT.run_account
    calls.clear()
    def interrupted(*args, **kwargs):
        if len(calls) == 2:
            raise RuntimeError("simulated-process-stop")
        return original(*args, **kwargs)
    monkeypatch.setattr(runner.ACCOUNT, "run_account", interrupted)
    target, cache_dir = tmp_path / "resumed", tmp_path / "checkpoint"
    with pytest.raises(RuntimeError, match="simulated-process-stop"):
        runner.run_study(tmp_path, review(), output=target, checkpoint_dir=cache_dir)
    assert len(calls) == 2 and not (target / "manifest.json").exists()
    monkeypatch.setattr(runner.ACCOUNT, "run_account", original)
    calls.clear()
    assert runner.run_study(tmp_path, review(), output=target, checkpoint_dir=cache_dir)["status"] == "completed"
    assert len(calls) == 2  # 四个不同参数账户中，前两个已有完整审计过的提交。
    left = json.loads((baseline / "analysis.json").read_text())
    right = json.loads((target / "analysis.json").read_text())
    assert left == right
    for file in baseline.rglob("*.csv"):
        assert file.read_bytes() == (target / file.relative_to(baseline)).read_bytes()
    metadata = json.loads((target / "manifest.json").read_text())
    assert metadata["checkpoint"]["restored_unique_accounts"] == 2
    assert metadata["checkpoint"]["computed_unique_accounts"] == 2


def test_changed_input_audit_never_reuses_previous_checkpoint(runner, tmp_path, monkeypatch):
    calls = patch_pipeline(runner, monkeypatch)
    cache_dir = tmp_path / "checkpoint"
    assert runner.run_study(tmp_path, review(), output=tmp_path / "first", checkpoint_dir=cache_dir)["status"] == "completed"
    assert len(calls) == 4
    data = runner.prepare_inputs(None, None)
    data["market"].audit["new_original_source"] = "corrected-date-evidence"
    monkeypatch.setattr(runner, "prepare_inputs", lambda *args, **kwargs: data)
    calls.clear()
    assert runner.run_study(tmp_path, review(), output=tmp_path / "changed", checkpoint_dir=cache_dir)["status"] == "completed"
    assert len(calls) == 4
    metadata = json.loads((tmp_path / "changed/manifest.json").read_text())
    assert metadata["checkpoint"]["restored_unique_accounts"] == 0


def test_complete_checkpoint_signature_covers_history_and_all_market_columns(runner, monkeypatch):
    patch_pipeline(runner, monkeypatch)
    data = runner.prepare_inputs(None, None)
    data["history"] = SimpleNamespace(_rows={"issuer": [1]}, _dates={"issuer": ["2018-01-01"]},
        _exclusions={}, _cache={"memo": 1})
    data["market"].bars = pd.DataFrame({"extra_execution_field": [1.]})
    module = runner._load("checkpoint_signature_integration_test", "h1_checkpoint.py")
    original = module.signature(runner._checkpoint_parts(data))
    data["history"]._cache["memo"] = 2
    assert module.signature(runner._checkpoint_parts(data)) == original
    data["history"]._rows["issuer"] = [2]
    assert module.signature(runner._checkpoint_parts(data)) != original
    data["history"]._rows["issuer"] = [1]
    data["market"].bars.iloc[0, 0] = 2.
    assert module.signature(runner._checkpoint_parts(data)) != original


def test_checkpoint_is_not_saved_when_executed_quote_audit_fails(runner, tmp_path, monkeypatch):
    patch_pipeline(runner, monkeypatch)
    monkeypatch.setattr(runner.MARKET, "audit_executed_quote_validity",
                        lambda *args: pd.DataFrame([dict(blocks_confirmation=True)]))
    target, cache_dir = tmp_path / "result", tmp_path / "checkpoint"
    result = runner.run_study(tmp_path, review(), output=target, checkpoint_dir=cache_dir)
    assert result["status"] == "blocked" and not (target / "manifest.json").exists()
    assert not list(cache_dir.rglob("ready.json"))


def test_input_change_during_account_execution_cannot_be_saved_or_published(runner, tmp_path, monkeypatch):
    patch_pipeline(runner, monkeypatch)
    data = runner.prepare_inputs(None, None)
    monkeypatch.setattr(runner, "prepare_inputs", lambda *args, **kwargs: data)
    original = runner.ACCOUNT.run_account
    def mutate(*args, **kwargs):
        result = original(*args, **kwargs)
        data["market"].audit["changed_while_running"] = True
        return result
    monkeypatch.setattr(runner.ACCOUNT, "run_account", mutate)
    target, cache_dir = tmp_path / "result", tmp_path / "checkpoint"
    result = runner.run_study(tmp_path, review(), output=target, checkpoint_dir=cache_dir)
    assert result["status"] == "blocked" and result["reason_code"] == "checkpoint-inputs-changed-during-run"
    assert not (target / "manifest.json").exists() and not list(cache_dir.rglob("ready.json"))


def test_conditional_allocation_gate_rejects_possible_retry_acquisition_without_changing_targets(runner, monkeypatch):
    patch_pipeline(runner, monkeypatch)
    data = runner.prepare_inputs(None, None)
    data["market"].audit["corporate_action_reconciliation"] = {"original_resolution": [{"evidence": dict(
        symbol="SH600001", source_publication_date="2024-01-09", record_date="2024-01-10",
        eligibility_no_acquisition_window=dict(start="2024-01-09", end="2024-01-10"))}]}
    plans = pd.DataFrame([dict(execution_date=pd.Timestamp("2024-01-08"),
        observation_date=pd.Timestamp("2024-01-07"), weights={"SH600001": .1})])
    before = plans.copy(deep=True)
    with pytest.raises(runner.InputAuditError, match="ordinary-allocation-acquisition-window-unverified"):
        runner.audit_conditional_allocations(plans, data["market"])
    pd.testing.assert_frame_equal(plans, before)
    plans.at[0, "weights"] = {"SH600002": .1}
    assert runner.audit_conditional_allocations(plans, data["market"]) == 1


def test_conditional_allocation_gate_covers_non_trade_incoming_shares(runner, monkeypatch):
    patch_pipeline(runner, monkeypatch)
    data = runner.prepare_inputs(None, None)
    data["market"].audit["corporate_action_reconciliation"] = {"original_resolution": [{"evidence": dict(
        symbol="SH600001", source_publication_date="2024-01-09", record_date="2024-01-10",
        eligibility_no_acquisition_window=dict(start="2024-01-09", end="2024-01-10"))}]}
    data["market"].lifecycle_events = pd.DataFrame([dict(kind="share-exchange",
        resolution_status="documented-share-exchange", new_symbol="SH600001", exchange_date="2024-01-09")])
    plans = pd.DataFrame([dict(execution_date="2024-01-08", observation_date="2024-01-07", weights={})])
    with pytest.raises(runner.InputAuditError, match="ordinary-allocation-acquisition-window-unverified"):
        runner.audit_conditional_allocations(plans, data["market"])


def test_input_or_post_account_failure_saves_only_reason_not_equity(runner, tmp_path, monkeypatch):
    monkeypatch.setattr(runner, "prepare_inputs", lambda *a, **k: (_ for _ in ()).throw(ValueError("input-coverage")))
    target = tmp_path / "blocked"
    result = runner.run_study(tmp_path, review(), output=target)
    assert result["status"] == "blocked" and result["investment_equity_published"] is False
    assert [p.name for p in target.iterdir()] == ["failure.json"]
    patch_pipeline(runner, monkeypatch)
    monkeypatch.setattr(runner.MARKET, "audit_executed_quote_validity", lambda *a: pd.DataFrame([{"blocks_confirmation": True}]))
    result = runner.run_study(tmp_path, review(), output=target)
    assert result["status"] == "blocked"
    assert [p.name for p in target.iterdir()] == ["failure.json"]


def test_hashed_summary_lists_are_not_cached_requests(runner, cache):
    (cache / ("a" * 64 + ".json")).write_text('[{"progress": 1}]')
    assert runner.load_financial_cache(cache, [SYMBOL])["audit"]["request_scope_complete"]


def test_first_event_only_exclusion_does_not_remove_later_income_history(runner, monkeypatch):
    financial = dict(income=[], forecast=[], express=[], audit={"request_scope_complete": True})
    monkeypatch.setattr(runner, "load_financial_cache", lambda *a: financial)
    received = []
    monkeypatch.setattr(runner.SIGNAL, "build_events", lambda **kw: [dict(symbol=SYMBOL,
        report_period="2018-06-30", eligible=True, reasons=[])])
    monkeypatch.setattr(runner.SIGNAL, "FinancialHistoryIndex", lambda rows, period_exclusions: received.append(period_exclusions))
    value = review()
    value["known_exclusions"] = [dict(symbol=SYMBOL, report_period="20180630", scope="first-event-only",
        reasons=["original-disclosure-precedes-delayed-vendor-record"])]
    market = SimpleNamespace(membership_intervals=pd.DataFrame({"symbol": ["SH600519"]}),
                             audit={"historical_pool_symbols": 1})
    result = runner.prepare_inputs("unused", value, market=market, signal_calendar=[])
    assert not result["events"][0]["eligible"]
    assert result["events"][0]["reasons"] == ["original-disclosure-precedes-delayed-vendor-record"]
    assert received == [{}]


def test_failure_reason_never_publishes_machine_path(runner, tmp_path, monkeypatch):
    monkeypatch.setattr(runner, "prepare_inputs", lambda *a, **k: (_ for _ in ()).throw(ValueError("bad file /Users/private/input")))
    result = runner.run_study(tmp_path, review(), output=tmp_path / "result")
    assert "/Users/" not in json.dumps(result)
    assert "/Users/" not in (tmp_path / "result" / "failure.json").read_text()


def test_paired_interval_uses_full_control_median_and_common_time_blocks(runner):
    dates = pd.date_range("2024-01-01", periods=130, freq="B")
    primary = pd.Series(np.repeat(.001, len(dates)), index=dates)
    controls = pd.DataFrame({str(seed): np.repeat(.0005 if seed < 19 else -.01, len(dates))
                             for seed in range(20)}, index=dates)
    result = runner.paired_control_comparison(primary, controls, replications=5)
    expected = (1.001 ** 250 - 1) - (1.0005 ** 250 - 1)
    assert result["annualized_difference"] == pytest.approx(expected)
    assert result["ci95"] == pytest.approx([expected, expected])
    assert len(result["control_annualized_distribution"]) == 20
    assert result["block_sessions"] == 63
    with pytest.raises(ValueError, match="aligned"):
        runner.paired_control_comparison(primary.iloc[:-1], controls, replications=5)


def test_exposure_diagnostics_use_actual_ledger_weights_and_report_missing_valuation(runner):
    dates = pd.to_datetime(["2024-01-08", "2024-01-09"])
    account = dict(equity=pd.DataFrame(dict(trade_date=dates, total_value=100., positions_value=20.)),
        holdings=pd.DataFrame(dict(trade_date=dates, symbol="SH600519", market_value=20.)))
    bars = pd.DataFrame(dict(trade_date=dates, symbol="SH600519", industry="330000",
        circulating_market_cap_lag=1000., amount_med20_lag=100., mom21_lag=.1))
    result = runner.exposure_diagnostics(account, bars)
    assert result["average_equity_exposure"] == pytest.approx(.2)
    assert result["average_industry_weights"]["330000"] == pytest.approx(.2)
    assert result["equity_weighted_momentum21_lag"] == pytest.approx(.1)
    assert result["valuation"]["status"] == "unavailable"


def test_export_failure_also_cannot_publish_partial_equity(runner, tmp_path, monkeypatch):
    patch_pipeline(runner, monkeypatch)
    monkeypatch.setattr(runner, "write_local_result_manifest", lambda *a, **k: (_ for _ in ()).throw(ValueError("manifest-contract")))
    target = tmp_path / "result"
    result = runner.run_study(tmp_path, review(), output=target)
    assert result["status"] == "blocked"
    assert [p.name for p in target.iterdir()] == ["failure.json"]


def test_missing_initial_timing_barrier_blocks_late_recovered_statement_only(runner):
    rows = [dict(ts_code=SYMBOL, end_date="20180630", ann_date="20180824", f_ann_date="20181213",
                 report_type="1", n_income_attr_p=2529222300.46)]
    source = [dict(symbol=SYMBOL, report_period="2018-06-30", publication_date="2018-12-13",
                   eligible=True, reasons=[], value_midpoint=2529222300.46)]
    events, audit = runner.apply_timing_barrier(source, rows)
    assert not events[0]["eligible"] and events[0]["reasons"] == ["missing-initial-timing"]
    assert source[0]["eligible"] and not source[0]["reasons"]
    assert rows[0]["f_ann_date"] == "20181213"  # 财务历史不提前可见。
    assert audit["blocked_periods"] == 1 and audit["date_difference_rows"] == 1
    assert audit["records"][0]["earliest_ann_date"] == "2018-08-24"


@pytest.mark.parametrize("published", ["2018-08-23", "2018-08-24"])
def test_earlier_or_same_date_quantitative_forecast_protects_timing_barrier(runner, published):
    income = [dict(ts_code=SYMBOL, end_date="20180630", ann_date="20180824", f_ann_date="20181213", report_type="1")]
    source = [dict(symbol=SYMBOL, report_period="2018-06-30", publication_date=published,
                   source="forecast", eligible=True, reasons=[])]
    events, audit = runner.apply_timing_barrier(source, income)
    assert events[0]["eligible"] and not events[0]["reasons"]
    assert audit["blocked_periods"] == 0 and audit["covered_by_earlier_quantitative_periods"] == 1


def test_default_prepare_merges_offline_dividends_before_loading_market(runner, cache, monkeypatch):
    calls = []
    report = {"actions": [], "records": []}
    monkeypatch.setattr(runner.MARKET, "local_action_share_multipliers", lambda **kw: calls.append("multipliers") or {})
    monkeypatch.setattr(runner.TUSHARE, "load_dividend_cache", lambda *a, **kw: calls.append("dividend-cache") or report)
    def market(**kwargs):
        calls.append("market")
        assert kwargs["symbols"] == ["SH600519"]
        assert kwargs["dividend_report"] is report
        return SimpleNamespace(membership_intervals=pd.DataFrame({"symbol": ["SH600519"]}),
                               audit={"historical_pool_symbols": 1})
    monkeypatch.setattr(runner.MARKET, "load_market_inputs", market)
    runner.prepare_inputs(cache, review(), signal_calendar=[])
    assert calls == ["multipliers", "dividend-cache", "market"]


def test_structured_entitlement_failure_preserves_source_identity_without_equity(runner, tmp_path, monkeypatch):
    patch_pipeline(runner, monkeypatch)
    event = dict(symbol="SH600519", ex_date="2024-01-09", record_date="2024-01-08", source_ref="https://official.test/div")
    def fail(*a, **kw):
        raise runner.ACCOUNT.EntitlementInputError(event, "missing-par-value", "requires documented par_value")
    monkeypatch.setattr(runner.ACCOUNT, "run_account", fail)
    result = runner.run_study(tmp_path, review(), output=tmp_path / "result")
    assert result["input_failure_audit"]["symbol"] == "SH600519"
    assert result["input_failure_audit"]["ex_date"] == "2024-01-09"
    assert result["input_failure_audit"]["source_ref"] == event["source_ref"]
    assert [p.name for p in (tmp_path / "result").iterdir()] == ["failure.json"]


def test_account_fingerprint_preserves_buy_order_when_cash_allocation_can_differ(runner):
    case = runner.case_registry()[0]
    a = [dict(execution_date="2024-01-08", observation_date="2024-01-07", weights={"SH600519": .1, "SZ002415": .1})]
    b = [dict(a[0], weights={"SZ002415": .1, "SH600519": .1})]
    assert runner.account_fingerprint(a, case) != runner.account_fingerprint(b, case)


def test_quote_audit_failure_preserves_only_failed_rows_with_case_and_account(runner, tmp_path, monkeypatch):
    patch_pipeline(runner, monkeypatch)
    monkeypatch.setattr(runner.MARKET, "audit_executed_quote_validity", lambda *a: pd.DataFrame([
        dict(symbol="SH600519", trade_date="2024-01-09", filled_shares=100, volume=0,
             reason="missing-realized-volume", blocks_confirmation=True),
        dict(symbol="SZ002415", trade_date="2024-01-09", filled_shares=100, volume=1000,
             reason="valid", blocks_confirmation=False)]))
    result = runner.run_study(tmp_path, review(), output=tmp_path / "result")
    audit = result["input_failure_audit"]
    assert audit["case_id"] == "base__primary" and audit["account_id"]
    assert [r["symbol"] for r in audit["quote_failures"]] == ["SH600519"]
    assert audit["quote_failures"][0]["filled_shares"] == 100
    assert [p.name for p in (tmp_path / "result").iterdir()] == ["failure.json"]


def test_failed_output_directory_can_be_replaced_by_complete_result(runner, tmp_path, monkeypatch):
    target = tmp_path / "result"
    target.mkdir()
    (target / "failure.json").write_text('{"status":"blocked"}')
    patch_pipeline(runner, monkeypatch)
    result = runner.run_study(tmp_path, review(), output=target)
    assert result["status"] == "completed" and not (target / "failure.json").exists()
    assert (target / "manifest.json").exists()


def test_public_market_audit_keeps_action_scope_without_cache_inventory(runner):
    source = dict(bar_rows=10, corporate_action_reconciliation=dict(
        counts={"matched": 2, "conflict": 1}, complete_history_proven=False,
        comparisons=[dict(symbol="SH600519", vendor_versions=[dict(cache_file="private-cache.json")])],
        unresolved_candidates=[dict(symbol="SZ002415", ex_date="2024-01-02", reasons=["cash-conflict"],
            record_date="2024-01-01", local_cash_per_share=.1, vendor_cash_per_share=.2,
            vendor_versions=[dict(cache_file="private-cache.json")])]))
    result = runner.public_market_audit(source)
    recon = result["corporate_action_reconciliation"]
    assert recon["counts"] == source["corporate_action_reconciliation"]["counts"]
    assert recon["comparison_rows"] == 1 and recon["unresolved_candidate_rows"] == 1
    assert recon["unresolved_candidates"][0]["symbol"] == "SZ002415"
    assert "cache_file" not in json.dumps(result)
    assert "comparisons" in source["corporate_action_reconciliation"]


def tax_row(value=.5, published="2020-01-01", valid="2020-01-01", status="documented"):
    return dict(symbol=SYMBOL, par_value_cny=value, source_publication_date=published,
                validity_start=valid, status=status, source_url="https://official.test/par-value")


def tax_action(ex="2020-06-01"):
    return dict(symbol=SYMBOL, ex_date=ex, stock_bonus_rate=.1, raw={"div_proc": "实施"})


def test_tax_basis_uses_strict_pre_action_publication_and_validity_without_one_cny_default(runner):
    mapping, audit = runner.select_tax_basis_evidence([tax_action()], {"evidence": [tax_row()]})
    evidence = mapping[(SYMBOL, "2020-06-01")]
    assert evidence["bonus_tax_par_value_per_share"] == .5
    assert evidence["source_publication_date"] == "2020-01-01" and evidence["raw_review_evidence"][0]["par_value_cny"] == .5
    for row in [tax_row(published="2020-06-01"), tax_row(valid="2020-06-01")]:
        missing, _ = runner.select_tax_basis_evidence([tax_action()], {"evidence": [row]})
        assert not missing
    assert audit["matched_action_dates"] == 1


def test_latest_invalid_or_conflicting_tax_evidence_blocks_without_old_source_rescue(runner):
    old = tax_row(.5, "2019-01-01", "2019-01-01")
    for latest in [[tax_row(1., status="invalid")], [tax_row(.2), tax_row(.5)]]:
        mapping, audit = runner.select_tax_basis_evidence([tax_action()], {"evidence": [old, *latest]})
        assert not mapping and audit["blocked_action_dates"] == 1
        assert audit["records"][0]["status"] in {"latest-evidence-invalid", "latest-evidence-conflict"}


def test_sina_and_dated_tax_basis_are_integrated_without_network_or_raw_overwrite(runner, cache, tmp_path, monkeypatch):
    sina = tmp_path / "sina"
    sina.mkdir()
    action = dict(ts_code=SYMBOL, symbol=SYMBOL, ex_date="2020-06-01", cash_per_share=0., share_multiplier=1.1)
    cash = {(SYMBOL, "2020-06-01"): dict(cash_per_share=0., share_multiplier=1.1, source_ref="https://sina.test/div")}
    monkeypatch.setattr(runner.SINA, "load_sina_actions", lambda *a: dict(actions=[action], cash_evidence=cash,
        scope_summary={"scope_sha256": "fixed-sina", "success": 1, "failed": 0}))
    monkeypatch.setattr(runner.MARKET, "local_action_share_multipliers", lambda **kw: {})
    seen = []
    original = tax_action()
    def dividends(*a, **kw):
        seen.append(kw)
        return dict(records=[original], actions=[])
    monkeypatch.setattr(runner.TUSHARE, "load_dividend_cache", dividends)
    def market(**kwargs):
        assert kwargs["independent_actions"] == [action] and kwargs["symbols"] == ["SH600519"]
        return SimpleNamespace(membership_intervals=pd.DataFrame({"symbol": ["SH600519"]}),
                               audit={"historical_pool_symbols": 1})
    monkeypatch.setattr(runner.MARKET, "load_market_inputs", market)
    value = review()
    value["independent_action_sources"] = {"scope_sha256": "fixed-sina"}
    result = runner.prepare_inputs(cache, value, signal_calendar=[], sina_actions_cache=sina,
        tax_basis_review={"evidence": [tax_row()]})
    assert len(seen) == 2 and seen[0]["cash_evidence"] == cash
    assert seen[1]["tax_basis_evidence"][(SYMBOL, "2020-06-01")]["bonus_tax_par_value_per_share"] == .5
    assert "bonus_tax_par_value_per_share" not in original["raw"]
    assert result["market"].audit["independent_action_sources"]["status"] == "loaded"


def test_missing_sina_does_not_prevent_basic_market_audit_but_declared_hash_mismatch_blocks(runner, cache, tmp_path, monkeypatch):
    monkeypatch.setattr(runner.MARKET, "local_action_share_multipliers", lambda **kw: {})
    monkeypatch.setattr(runner.TUSHARE, "load_dividend_cache", lambda *a, **kw: {"records": [], "actions": []})
    monkeypatch.setattr(runner.MARKET, "load_market_inputs", lambda **kw: SimpleNamespace(
        membership_intervals=pd.DataFrame({"symbol": ["SH600519"]}), audit={"historical_pool_symbols": 1}))
    value = review()
    value["independent_action_sources"] = {"scope_sha256": "expected"}
    missing = runner.prepare_inputs(cache, value, signal_calendar=[], sina_actions_cache=tmp_path / "absent")
    assert missing["market"].audit["independent_action_sources"]["status"] == "missing-cache"
    existing = tmp_path / "exists"
    existing.mkdir()
    monkeypatch.setattr(runner.SINA, "load_sina_actions", lambda *a: dict(actions=[], cash_evidence={}, scope_summary={"scope_sha256": "wrong"}))
    with pytest.raises(ValueError, match="scope-hash"):
        runner.prepare_inputs(cache, value, signal_calendar=[], sina_actions_cache=existing)


def test_audit_only_prepares_inputs_without_schedules_accounts_or_manifest(runner, tmp_path, monkeypatch):
    patch_pipeline(runner, monkeypatch)
    monkeypatch.setattr(runner.PORTFOLIO, "build_schedules", lambda *a, **kw: pytest.fail("schedule ran"))
    monkeypatch.setattr(runner.ACCOUNT, "run_account", lambda *a, **kw: pytest.fail("account ran"))
    target = tmp_path / "input-audit"
    result = runner.run_study(tmp_path, review(), output=target, audit_only=True)
    assert result["status"] == "input-audit-completed"
    assert [p.name for p in target.iterdir()] == ["input-audit.json"]
    data = json.loads((target / "input-audit.json").read_text())
    assert set(data) == {"financial", "market", "review"}


def test_cli_passes_audit_only_and_explicit_evidence_locations(runner, tmp_path, monkeypatch):
    received = []
    monkeypatch.setattr(runner, "run_study", lambda *a, **kw: received.append(kw) or {"status": "input-audit-completed"})
    monkeypatch.setattr(sys, "argv", ["h1_run.py", "--financial-cache", str(tmp_path), "--review", "review.json",
        "--sina-actions-cache", "sina", "--tax-basis-review", "tax.json", "--lifecycle-review", "life.json",
        "--audit-only", "--output", "audit"])
    assert runner.main() == 0
    assert received[0]["audit_only"] is True and received[0]["sina_actions_cache"] == Path("sina")
    assert received[0]["tax_basis_review"] == Path("tax.json")
    assert received[0]["lifecycle_review"] == Path("life.json")


@pytest.mark.parametrize("value", [0., -.5, float("inf"), True])
def test_invalid_latest_tax_value_does_not_inject_or_fall_back(runner, value):
    old = tax_row(.5, "2019-01-01", "2019-01-01")
    mapping, audit = runner.select_tax_basis_evidence([tax_action()], {"evidence": [old, tax_row(value)]})
    assert not mapping and audit["records"][0]["status"] == "latest-evidence-invalid"


def test_audit_only_failure_does_not_leave_old_audit_or_touch_completed_account(runner, tmp_path, monkeypatch):
    target = tmp_path / "audit"
    target.mkdir()
    (target / "input-audit.json").write_text('{"old":true}')
    monkeypatch.setattr(runner, "prepare_inputs", lambda *a, **kw: (_ for _ in ()).throw(ValueError("input-not-ready")))
    result = runner.run_study(tmp_path, review(), output=target, audit_only=True)
    assert result["status"] == "blocked" and [p.name for p in target.iterdir()] == ["failure.json"]
    (target / "manifest.json").write_text('{"study_id":"kept"}')
    with pytest.raises(ValueError, match="already-contains"):
        runner.run_study(tmp_path, review(), output=target, audit_only=True)
    assert json.loads((target / "manifest.json").read_text()) == {"study_id": "kept"}


def test_original_action_review_is_optional_and_preserves_explicit_document_source(runner, cache, tmp_path, monkeypatch):
    monkeypatch.setattr(runner.MARKET, "local_action_share_multipliers", lambda **kw: {})
    monkeypatch.setattr(runner.TUSHARE, "load_dividend_cache", lambda *a, **kw: {"records": [], "actions": []})
    source = "https://static.cninfo.com.cn/finalpage/2024-06-21/1220415873.PDF"
    document = dict(schema_version=1, events=[dict(symbol="SH603883", ex_date="2024-06-27",
        record_date="2024-06-26", pay_date="2024-06-27", share_available_date="2024-06-27",
        cash_per_share=.66, share_multiplier=1.3, stock_bonus_rate=0., capital_conversion_rate=.3,
        source_ref=source, source_publication_date="2024-06-21", pages=[1, 2],
        status="documented", basis="gross-CNY-per-pre-action-share")])
    file = tmp_path / "original.json"
    file.write_text(json.dumps(document))
    received = []
    def market(**kwargs):
        received.append(kwargs)
        return SimpleNamespace(membership_intervals=pd.DataFrame({"symbol": ["SH600519"]}),
                               audit={"historical_pool_symbols": 1})
    monkeypatch.setattr(runner.MARKET, "load_market_inputs", market)
    prepared = runner.prepare_inputs(cache, review(), signal_calendar=[], original_action_review=file)
    assert received[0]["original_action_review"] == document
    assert source in json.dumps(prepared["market"].audit["original_action_review_input"])
    assert prepared["market"].audit["original_action_review_input"]["review_sha256"]
    runner.prepare_inputs(cache, review(), signal_calendar=[], original_action_review=tmp_path / "missing.json")
    assert "original_action_review" not in received[1]


def test_lifecycle_review_is_optional_and_forwards_documented_exchange_source(runner, cache, tmp_path, monkeypatch):
    monkeypatch.setattr(runner.MARKET, "local_action_share_multipliers", lambda **kw: {})
    monkeypatch.setattr(runner.TUSHARE, "load_dividend_cache", lambda *a, **kw: {"records": [], "actions": []})
    source = "https://official.test/000418-final-exchange.pdf"
    payload = dict(schema_version=1, events=[dict(symbol="SZ000418", kind="share-exchange", new_symbol="SZ000333",
        exchange_date="2019-06-21", share_available_date="2019-06-24", ratio=.342,
        source_ref=source, source_publication_date="2019-06-20", fractional_policy="floor-whole-shares-conservative")])
    received = []
    def market(**kwargs):
        received.append(kwargs)
        return SimpleNamespace(membership_intervals=pd.DataFrame({"symbol": ["SH600519"]}),
                               audit={"historical_pool_symbols": 1})
    monkeypatch.setattr(runner.MARKET, "load_market_inputs", market)
    data = runner.prepare_inputs(cache, review(), signal_calendar=[], lifecycle_review=payload)
    assert received[0]["lifecycle_review"] == payload
    assert source in json.dumps(data["market"].audit["lifecycle_review_input"])
    runner.prepare_inputs(cache, review(), signal_calendar=[], lifecycle_review=tmp_path / "missing.json")
    assert "lifecycle_review" not in received[1]


def test_only_documented_exchanges_reach_account_and_actual_ledger_reaches_postaudit(runner, tmp_path, monkeypatch):
    patch_pipeline(runner, monkeypatch)
    dates = pd.to_datetime(["2024-01-08", "2024-01-09", "2024-01-10"])
    events = pd.DataFrame([
        dict(symbol="SZ000418", kind="share-exchange", resolution_status="documented-share-exchange",
             new_symbol="SZ000333", exchange_date=dates[1], share_available_date=dates[2], ratio=.342),
        dict(symbol="SZ000001", kind="share-exchange", resolution_status="resolved"),
        dict(symbol="SZ000002", kind="delisting", resolution_status="unresolved")])
    market = SimpleNamespace(calendar=dates, bars=pd.DataFrame(), corporate_actions=pd.DataFrame(), lifecycle_events=events, audit={})
    monkeypatch.setattr(runner, "prepare_inputs", lambda *a, **kw: dict(market=market, events=[], history=None,
        signal_calendar=dates, financial_audit={}, review=review()))
    ledger = pd.DataFrame([dict(symbol="SZ000418", new_symbol="SZ000333", execution_date=dates[1], old_shares=600, new_shares=205)])
    calls, audits = [], []
    def account(*args, **kwargs):
        passed = pd.DataFrame(kwargs.pop("lifecycle_events"))
        assert list(passed.symbol) == ["SZ000418"]
        calls.append(1)
        result = fake_account(*args, **kwargs)
        result["lifecycle"] = ledger.copy()
        return result
    monkeypatch.setattr(runner.ACCOUNT, "run_account", account)
    def audit(holdings, lifecycle_events, calendar, executed_lifecycle=None):
        assert executed_lifecycle is not None and executed_lifecycle.equals(ledger)
        audits.append(1)
        return pd.DataFrame()
    monkeypatch.setattr(runner.MARKET, "audit_held_lifecycle_events", audit)
    result = runner.run_study(tmp_path, review(), output=tmp_path / "result")
    assert result["status"] == "completed" and calls and len(calls) == len(audits)
    primary = json.loads((tmp_path / "result/manifest.json").read_text())["full_account_ids"][0]
    assert (tmp_path / "result/raw" / primary / "lifecycle.csv").exists()


def test_account_cost_summary_matches_cash_fees_ex_date_taxes_and_separate_fraction_marks(runner):
    dates = pd.to_datetime(["2024-01-02", "2024-01-03", "2024-01-04"])
    equity = pd.DataFrame(dict(trade_date=dates, total_value=[1000., 2000., 1000.],
        daily_return=[0., 1., -.5], cash_ratio=1.))
    trades = pd.DataFrame([
        dict(trade_date=dates[0], symbol="SH600519", side="buy", filled_shares=100, price=10.02,
             gross_value=1002., commission=5., stamp_tax=0., transfer_fee=.01),
        dict(trade_date=dates[1], symbol="SH600519", side="sell", filled_shares=100, price=9.98,
             gross_value=998., commission=5., stamp_tax=.5, transfer_fee=.01)])
    claims = pd.DataFrame([
        dict(ex_date=dates[1], claim_kind="cash_dividend", tax_amount=2., amount=8., paid_date=dates[2]),
        dict(ex_date=dates[2], claim_kind="stock_bonus_tax", tax_amount=1., amount=-1., paid_date=pd.NaT)])
    ordinary = pd.DataFrame([dict(trade_date=dates[2], uncredited_fractional_value_cny=.4,
        fractional_value_upper_bound_cny=6., bonus_tax_rounding_surcharge_cny=.08,
        bonus_tax_rounding_upper_bound_cny=.2, fractional_pressure_value_cny=.48,
        fractional_pressure_upper_bound_cny=6.2)])
    exchange = pd.DataFrame([dict(executed_date=dates[1], status="executed",
        uncredited_fractional_value_cny=.6, fractional_value_upper_bound_cny=10.)])
    account = dict(equity=equity, trades=trades, receivables=claims, actions=ordinary, lifecycle=exchange,
        cash=pd.DataFrame([dict(trade_date=dates[2], event="dividend_tax", amount=-2.)]))
    bars = pd.DataFrame(dict(trade_date=dates[:2], symbol="SH600519", open=10.))
    before = equity.copy(deep=True)
    costs = runner.summarize_account(account, raw_bars=bars)["cost_summary"]
    parts = costs["components"]
    assert costs["status"] == "available"
    assert {k: v["total_cny"] for k, v in parts.items()} == pytest.approx(dict(
        commission=10., stamp_tax=.5, transfer_fee=.02, slippage=4., cash_dividend_tax=2., stock_bonus_tax=1.))
    assert parts["cash_dividend_tax"]["annualized_nav_drag"] == pytest.approx((2 / 2000) * 250 / 3)
    assert parts["stock_bonus_tax"]["annualized_nav_drag"] == pytest.approx((1 / 1000) * 250 / 3)
    assert costs["total_cny"] == pytest.approx(17.52)
    assert costs["annualized_nav_drag"] == pytest.approx((7.01 / 1000 + 9.51 / 2000 + 1 / 1000) * 250 / 3)
    fractions = costs["fractional_rights"]
    assert fractions["ordinary_distributions"]["fractional_pressure_value_cny"] == .48
    assert fractions["ordinary_distributions"]["bonus_tax_rounding_surcharge_cny"] == .08
    assert fractions["share_exchanges"]["uncredited_fractional_value_cny"] == .6
    pd.testing.assert_frame_equal(equity, before)


def test_account_cost_summary_marks_missing_ledgers_unavailable_and_actual_empty_trades_zero(runner):
    dates = pd.to_datetime(["2024-01-02", "2024-01-03"])
    equity = pd.DataFrame(dict(trade_date=dates, total_value=1000., daily_return=0., cash_ratio=1.))
    account = dict(equity=equity, trades=pd.DataFrame(), receivables=pd.DataFrame(), actions=pd.DataFrame())
    costs = runner.summarize_account(account)["cost_summary"]
    assert costs["status"] == "partial" and costs["total_cny"] is None
    assert all(costs["components"][name]["total_cny"] == 0 for name in ["commission", "stamp_tax", "transfer_fee", "slippage"])
    assert costs["components"]["cash_dividend_tax"]["status"] == "unavailable"
    assert costs["components"]["stock_bonus_tax"]["total_cny"] is None
    assert costs["fractional_rights"]["ordinary_distributions"]["status"] == "unavailable"
    account["trades"] = pd.DataFrame([dict(trade_date=dates[0], symbol="SH600519", side="buy",
        filled_shares=100, price=10.02, gross_value=1002., commission=5.)])
    missing = runner.summarize_account(account)["cost_summary"]["components"]
    assert missing["commission"]["total_cny"] == 5
    assert missing["stamp_tax"]["total_cny"] is None and missing["slippage"]["status"] == "unavailable"
