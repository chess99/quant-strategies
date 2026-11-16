"""实际runner的输入投影、原截面接口与失败输出；仅使用合成市场。"""

import importlib.util
import json
from pathlib import Path
import sys

import pandas as pd
import pytest

from quant_research.data.security_master import normalize_symbol
from quant_research.data.store import ResearchDataStore
from quant_research.data.contracts import DatasetManifest, QualityGrade


HERE = Path(__file__).resolve().parents[1]


def load(filename, name):
    spec = importlib.util.spec_from_file_location(name, filename)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def module():
    return load(HERE / "run_strict_cases.py", "amihud_cases_test_runner")


def test_narrow_signal_market_calls_original_full_cross_and_status_without_dense_arrays(module, tmp_path):
    store = ResearchDataStore(tmp_path)
    research = load(HERE / "research.py", "amihud_cases_research")
    dates = pd.bdate_range("2024-01-02", periods=3)
    pieces = []
    for day in dates:
        frame = research.synthetic_frame()
        frame["trade_date"], frame["symbol"] = day, "SH" + frame.code.str[:6]
        pieces.append(frame)
    panel = pd.concat(pieces, ignore_index=True)
    item = store.write_parquet("price_liquidity_panel", panel, "year=2024/data.parquet")
    store.write_manifest(DatasetManifest(schema_version=1, dataset="price_liquidity_panel", provider="synthetic",
        quality_grade=QualityGrade.B, row_count=len(panel), columns=list(panel), data_files=[item]))
    market = module.NarrowSignalMarket(store)
    assert len(market.symbols) == 2000 and list(market.calendar) == list(dates)
    assert not hasattr(market, "arrays")
    original = module.LEGACY.Market.__new__(module.LEGACY.Market)
    original.frame = panel.set_index("trade_date")
    cols = [field for field in module.SIGNAL_COLUMNS if field in panel]
    pd.testing.assert_frame_equal(market.cross(dates[1])[cols], original.cross(dates[1])[cols])
    codes = list(panel.code.unique()[:12])
    pd.testing.assert_frame_equal(market.status(codes, dates[1]), original.status(codes, dates[1]))
    assert market.cross(dates[1]).shape[0] == 2000


def test_canonical_projection_replaces_only_exact_reviewed_keys_and_retains_other_conflicts(module):
    action = dict(symbol="SH600540", ex_date=pd.Timestamp("2015-11-13"), pay_date=pd.NaT,
        record_date=pd.NaT, cash_per_share=0., share_multiplier=1.3, share_available_date=pd.NaT,
        action_requires_manual_review=True, source_ref="local", quality_grade="B")
    other = dict(action, symbol="SH600001")
    facts = dict(cash_per_share=0., share_multiplier=1.3, record_date="2015-11-12", pay_date=None,
        share_available_date="2015-11-16", stock_bonus_rate=0., capital_conversion_rate=.3,
        bonus_tax_par_value_per_share=None, bonus_tax_basis_source_ref=None)
    audit = dict(events=[dict(event_key="SH600540@2015-11-13", reviewed_terms=facts,
        economic_term_status="sufficient-for-this-known-key", original_document_ids=["official"] )])
    unresolved = [dict(symbol=s, ex_date="2015-11-13", record_date=None, reasons=["missing-pay-date"])
                  for s in ("SH600540", "SH600001")]
    before = pd.DataFrame([action, other]); pristine = before.copy(deep=True)
    projected, candidates = module.canonical_projection(before, unresolved, audit)
    pd.testing.assert_frame_equal(before, pristine)
    fixed = projected.set_index("symbol").loc["SH600540"]
    assert fixed.record_date == pd.Timestamp("2015-11-12")
    assert fixed.share_available_date == pd.Timestamp("2015-11-16")
    assert not fixed.action_requires_manual_review
    assert any(c["symbol"] == "SH600001" for c in candidates)
    assert not any(c["symbol"] == "SH600540" for c in candidates)
    assert projected.set_index("symbol").loc["SH600001", "action_requires_manual_review"]


def test_canonical_projection_refuses_incomplete_or_conflicting_components(module):
    facts = dict(cash_per_share=0., share_multiplier=1.3, record_date="2015-11-12", pay_date=None,
        share_available_date="2015-11-16", stock_bonus_rate=.2, capital_conversion_rate=0.)
    audit = dict(events=[dict(event_key="SH600540@2015-11-13", reviewed_terms=facts,
                             economic_term_status="sufficient-for-this-known-key")])
    with pytest.raises(ValueError, match="canonical"):
        module.canonical_projection(pd.DataFrame(), [], audit)


def test_raw_execution_cache_handles_unknown_state_without_using_end_of_day_pause(module, tmp_path, monkeypatch):
    store = ResearchDataStore(tmp_path / "store"); store.initialize()
    store.manifest_path("daily_market_state").write_text("{}")
    qlib = tmp_path / "qlib"; (qlib / "calendars").mkdir(parents=True)
    dates = pd.bdate_range("2024-01-02", periods=25)
    (qlib / "calendars/day.txt").write_text("\n".join(str(day.date()) for day in dates))
    (qlib / "source-manifest.json").write_text("{}")
    symbols = ["SH600000", "SH600001"]
    master = pd.DataFrame(dict(symbol=symbols, listing_date=dates[0]))
    prices = pd.DataFrame(dict(open=10., high=10., low=10., close=10., volume=100_000.,
                               money=1_000_000., factor=1.), index=dates)
    def raw_prices(*args, **kwargs):
        return prices.copy()
    def states(self, name, columns, symbol=None, **kwargs):
        frame = pd.DataFrame(dict(symbol=symbol, trade_date=dates, paused=True,
            is_st=(None if symbol == symbols[0] else False), high_limit=11., low_limit=9., no_price_limit=False,
            status_quality="B", st_quality="B", limit_quality="B", status_source="qlib-community-cn/derived",
            st_source="dated-source", limit_source="dated-source"))
        return frame.reindex(columns=columns)
    monkeypatch.setattr(module.MARKET, "_raw_prices", raw_prices)
    monkeypatch.setattr(module.MARKET._Reader, "read", states)
    actions = pd.DataFrame(columns=["symbol", "ex_date", "share_multiplier"])
    bars = module._raw_bars(store, symbols, actions, master, qlib, str(dates[20].date()),
                            str(dates[-1].date()), tmp_path / "bars.parquet")
    assert set(bars.symbol) == set(symbols)
    assert not bars.paused.any()  # Derived full-day paused=True is not a known preopen fact.
    assert bars[bars.symbol.eq(symbols[0])].buy_blocked.isna().all()
    assert bars[bars.symbol.eq(symbols[1])].buy_blocked.eq(False).all()


def toy(module, sessions=24):
    fixture = load(HERE / "tests/test_strict_replay.py", "amihud_cases_market_fixture")
    market = fixture.SyntheticMarket(sessions=sessions)
    return module.CaseInputs(market=market, bars=market.bars(), calendar=market.calendar[21:],
        actions=pd.DataFrame(), unresolved_actions=[], lifecycle_events=pd.DataFrame(),
        metadata=dict(scope="synthetic-only", source_input_acceptance="controlled-test"))


def test_passed_synthetic_case_exports_only_after_full_path_and_independent_validation(module, tmp_path):
    inputs = toy(module)
    status = module.run_case(inputs, "baseline", tmp_path / "passed")
    assert status["status"] == "passed-private-account"
    folder = tmp_path / "passed"
    assert (folder / "raw/equity.csv.gz").exists()
    assert json.loads((folder / "validation.json").read_text())["all_passed"]
    assert json.loads((folder / "execution-audit.json").read_text())["blocking_action_events"] == []


def test_success_manifest_preserves_executed_source_hashes_beyond_input_summary_normalization(module, tmp_path):
    inputs = toy(module)
    inputs.metadata.update(source_sha256={"studies/amihud-liquidity-premium/strict_replay.py": "a" * 64},
        execution_wrapper_source_sha256={"studies/amihud-liquidity-premium/run_matrix.py": "b" * 64},
        input_manifest_sha256={"price_liquidity_panel": "c" * 64},
        additional_execution_action_reviews=[dict(source="studies/amihud-liquidity-premium/strict-control-action-review.json", sha256="d" * 64)])
    module.run_case(inputs, "baseline", tmp_path / "passed")
    manifest = json.loads((tmp_path / "passed/manifest.json").read_text())
    assert manifest["execution_source_sha256"]["studies/amihud-liquidity-premium/strict_replay.py"] == "a" * 64
    assert manifest["execution_source_sha256"]["studies/amihud-liquidity-premium/run_matrix.py"] == "b" * 64
    assert manifest["execution_input_audit"]["input_manifest_sha256"]["price_liquidity_panel"] == "c" * 64
    assert manifest["execution_input_audit"]["additional_execution_action_reviews"][0]["sha256"] == "d" * 64
    assert isinstance(manifest["inputs"], list) and {row["dataset"] for row in manifest["inputs"]} >= {"price_liquidity_panel", "stock_raw_execution_quotes"}


def test_uncovered_actual_holding_cannot_disappear_or_publish_wealth(module, tmp_path):
    inputs = toy(module)
    first = inputs.market.policies.load_models()["baseline"].build_plan(inputs.market.base, 1_000_000.)["names"][0]
    symbol = normalize_symbol(first)
    inputs.unresolved_actions = [dict(symbol=symbol, ex_date=None, record_date=None,
                                     reasons=["vendor-dividend-coverage-unresolved"])]
    status = module.run_case(inputs, "baseline", tmp_path / "failed")
    assert status["status"] == "input-failed"
    assert status["blocking_event_keys"] == [symbol + "@undated"]
    assert not list((tmp_path / "failed").glob("**/equity*"))
    assert not list((tmp_path / "failed").glob("**/trades*"))
    assert "metrics" not in json.loads((tmp_path / "failed/failure.json").read_text())


def test_native_entitlement_failure_only_exports_event_reasons(module, tmp_path):
    inputs = toy(module)
    code = inputs.market.policies.load_models()["baseline"].build_plan(inputs.market.base, 1_000_000.)["names"][0]
    symbol = normalize_symbol(code)
    inputs.actions = pd.DataFrame([dict(symbol=symbol, ex_date=inputs.calendar[1], pay_date=pd.NaT,
        record_date=inputs.calendar[0], cash_per_share=.1, share_multiplier=1., source_ref="synthetic/official")])
    inputs.unresolved_actions = [dict(symbol=symbol, ex_date="2030-01-02", record_date=None,
                                     reasons=["record-date-missing-or-invalid"])]
    status = module.run_case(inputs, "baseline", tmp_path / "failed")
    assert status["status"] == "input-failed"
    assert status["blocking_event_keys"] == [symbol + "@" + str(inputs.calendar[1].date())]
    assert not list((tmp_path / "failed").glob("**/equity*"))
    assert "metrics" not in status


@pytest.mark.parametrize("variant,phase", [("baseline", 1), ("industry_cap", 0)])
def test_stage_only_accepts_original_versions_and_registered_phases(module, tmp_path, variant, phase):
    with pytest.raises(ValueError):
        module.run_case(toy(module), variant, tmp_path / "bad", phase=phase)


def test_explicit_case_parameters_reach_independent_policy_and_native_account(module, tmp_path):
    result = module.run_case(toy(module, sessions=29), "baseline", tmp_path / "registered", phase=5,
        initial_cash=200_000., slippage_bps=30, max_adv=.005, execution_delay_sessions=1,
        cash_dividend_tax=.20)
    assert result["status"] == "passed-private-account"
    assert result["parameters"]["initial_cash"] == 200_000.
    assert result["parameters"]["slippage"] == .003
    assert result["parameters"]["max_adv"] == .005
    assert result["execution_delay_sessions"] == 1
    trades = pd.read_csv(tmp_path / "registered/raw/trades.csv.gz")
    assert trades.trade_date.min() == "2024-02-08"  # calendar index27: phase5 then one delay


def test_separate_directory_guard_includes_phase_and_policy_identity(module, tmp_path):
    inputs = toy(module, sessions=29)
    module.run_case(inputs, "baseline", tmp_path / "same")
    with pytest.raises(ValueError, match="separate output"):
        module.run_case(inputs, "baseline", tmp_path / "same", phase=5)
    with pytest.raises(ValueError, match="separate output"):
        module.run_case(inputs, "baseline", tmp_path / "same", policy_identity={"control": "U", "seed": 0})


def qualification_inputs():
    dates = pd.bdate_range("2024-01-02", periods=25)
    symbol, ex, record = "SH600000", dates[23], dates[22]
    action = dict(symbol=symbol, ex_date=ex, record_date=pd.NaT, pay_date=pd.NaT,
        cash_per_share=0., share_multiplier=1.3, stock_bonus_rate=float("nan"),
        capital_conversion_rate=float("nan"), share_available_date=pd.NaT,
        vendor_cash_per_share=float("nan"), vendor_share_multiplier=float("nan"),
        source_ref="local/unknown-terms", action_requires_manual_review=True,
        action_audit_flags=("vendor-unknown-or-invalid-terms",))
    version = dict(record_date=str(record.date()), source_ref="tushare-compatible/dividend/600000.SH/event",
                   raw=dict(div_proc="实施"))
    candidate = dict(symbol=symbol, ex_date=str(ex.date()), record_date=None,
        reasons=["vendor-unknown-or-invalid-terms", "record-date-missing-or-invalid"], vendor_versions=[version])
    return dates, pd.DataFrame([action]), [candidate]


@pytest.mark.parametrize("owns_on_record", [False, True])
def test_unique_known_record_date_only_qualifies_rights_without_repairing_unknown_economics(module, owns_on_record):
    dates, actions, candidates = qualification_inputs()
    original = actions.copy(deep=True)
    recovered, remaining, audit = module.restore_registration_dates(actions, candidates, dates)
    pd.testing.assert_frame_equal(actions, original)
    assert recovered.iloc[0].record_date == dates[22]
    assert recovered.iloc[0].action_requires_manual_review
    assert recovered.iloc[0].cash_per_share == 0.
    assert pd.isna(recovered.iloc[0].stock_bonus_rate) and pd.isna(recovered.iloc[0].capital_conversion_rate)
    assert pd.isna(recovered.iloc[0].vendor_cash_per_share) and pd.isna(recovered.iloc[0].vendor_share_multiplier)
    assert recovered.iloc[0].action_audit_flags == original.iloc[0].action_audit_flags
    assert remaining[0]["reasons"] == candidates[0]["reasons"]
    assert remaining[0]["record_date"] == str(dates[22].date())
    assert audit[0]["economic_fields_changed"] is False
    bars = pd.DataFrame(dict(symbol="SH600000", trade_date=dates, open=10., close=10., volume=100_000.,
                             paused=False, buy_blocked=False, sell_blocked=False))
    plans = [dict(execution_date=dates[20], observation_date=dates[19], weights={"SH600000": .5})]
    plans.append(dict(execution_date=dates[23] if owns_on_record else dates[21],
                      observation_date=dates[22] if owns_on_record else dates[20], weights={}))
    kwargs = dict(initial_cash=10_000., commission=0., min_commission=0., slippage=0., asset_type="stock")
    # 原未知登记日即使早已卖光也阻断；恢复有据登记日后只检查真实收盘资格。
    with pytest.raises(module.STRICT.ACCOUNT.EntitlementInputError):
        module.STRICT.ACCOUNT.run_account(bars, dates, plans, actions=actions, **kwargs)
    if owns_on_record:
        with pytest.raises(module.STRICT.ACCOUNT.EntitlementInputError) as error:
            module.STRICT.ACCOUNT.run_account(bars, dates, plans, actions=recovered, **kwargs)
        assert error.value.audit["reason_code"] == "corporate-action-manual-review"
        assert error.value.audit["record_date"] == str(dates[22].date())
    else:
        result = module.STRICT.ACCOUNT.run_account(bars, dates, plans, actions=recovered, **kwargs)
        held = module.MARKET.audit_held_action_conflicts(result["holdings"], remaining, dates)
        assert held.empty and result["receivables"].empty
        assert result["actions"].iloc[0].entitled_shares == 0


@pytest.mark.parametrize("bad", ["version-conflict", "comparison-version-conflict", "local-conflict", "official-conflict", "missing-version-date",
                                "non-session-date", "not-before-ex", "complex-event", "not-implemented"])
def test_registration_date_projection_rejects_ambiguous_or_complex_eligibility(module, bad):
    dates, actions, candidates = qualification_inputs()
    options = {}
    key = candidates[0]["symbol"] + "@" + candidates[0]["ex_date"]
    if bad == "version-conflict":
        candidates[0]["vendor_versions"].append(dict(candidates[0]["vendor_versions"][0], record_date=str(dates[21].date())))
    elif bad == "comparison-version-conflict":
        options["comparisons"] = [dict(candidates[0], vendor_versions=[candidates[0]["vendor_versions"][0],
            dict(candidates[0]["vendor_versions"][0], record_date=str(dates[21].date()))])]
    elif bad == "local-conflict":
        actions.loc[0, "record_date"] = dates[21]
    elif bad == "official-conflict":
        options["known_dates"] = {key: {str(dates[21].date())}}
    elif bad == "missing-version-date":
        candidates[0]["vendor_versions"].append(dict(candidates[0]["vendor_versions"][0], record_date=None))
    elif bad == "non-session-date":
        candidates[0]["vendor_versions"][0]["record_date"] = "2024-01-27"
    elif bad == "not-before-ex":
        candidates[0]["vendor_versions"][0]["record_date"] = candidates[0]["ex_date"]
    elif bad == "complex-event":
        options["complex_keys"] = {key}
    else:
        candidates[0]["vendor_versions"][0]["raw"]["div_proc"] = "预案"
    original = actions.copy(deep=True)
    restored, remaining, audit = module.restore_registration_dates(actions, candidates, dates, **options)
    pd.testing.assert_frame_equal(restored, original)
    assert remaining[0]["record_date"] is None and audit == []


def test_registered_cash_tax_pressure_uses_its_own_previous_close_nav_budget(module, tmp_path, monkeypatch):
    inputs = toy(module, sessions=60)
    code = inputs.market.policies.load_models()["baseline"].build_plan(inputs.market.base, 1_000_000.)["names"][0]
    symbol = normalize_symbol(code)
    ex = inputs.market.calendar[22]
    inputs.bars.loc[inputs.bars.symbol.eq(symbol) & inputs.bars.trade_date.ge(ex), ["open", "close"]] = 5.
    inputs.actions = pd.DataFrame([dict(symbol=symbol, record_date=inputs.market.calendar[21], ex_date=ex,
        pay_date=inputs.market.calendar[23], cash_per_share=5., share_multiplier=1., source_ref="synthetic/official-dividend")])
    original = module.STRICT.FrozenAmihudPolicy
    policies = []
    def spawn(*args, **kwargs):
        policy = original(*args, **kwargs); policies.append(policy); return policy
    monkeypatch.setattr(module.STRICT, "FrozenAmihudPolicy", spawn)
    gross = module.run_case(inputs, "baseline", tmp_path / "cash-tax-0", cash_dividend_tax=0.)
    pressure = module.run_case(inputs, "baseline", tmp_path / "cash-tax-20", cash_dividend_tax=.2)
    assert gross["status"] == pressure["status"] == "passed-private-account"
    assert policies[0] is not policies[1]
    refresh = inputs.market.calendar[51]
    budgets = []
    for i, folder in enumerate(("cash-tax-0", "cash-tax-20")):
        equity = pd.read_csv(tmp_path / folder / "raw/equity.csv.gz", parse_dates=["trade_date"]).set_index("trade_date")
        trace = next(row for row in policies[i].trace if row["trade_date"] == refresh)
        assert trace["plan_nav"] == equity.loc[inputs.market.calendar[50], "total_value"]
        budgets.append(trace["plan_nav"])
    assert budgets[0] > budgets[1]
    assert gross["parameters"]["cash_dividend_tax"] == 0.
    assert pressure["parameters"]["cash_dividend_tax"] == .2
    assert module.PARAMETERS["cash_dividend_tax"] == 0.  # No global stress override.
    with pytest.raises(ValueError, match="separate"):
        module.run_case(inputs, "baseline", tmp_path / "cash-tax-0", cash_dividend_tax=.2)
    assert json.loads((tmp_path / "cash-tax-0/manifest.json").read_text())["parameters"]["cash_dividend_tax"] == 0.


@pytest.mark.parametrize("tax", [-.2, .1, True, "0.2"])
def test_cash_tax_interface_only_accepts_registered_zero_or_twenty_percent(module, tmp_path, tax):
    with pytest.raises(ValueError, match="tax"):
        module.run_case(toy(module), "baseline", tmp_path / "bad-tax", cash_dividend_tax=tax)


def test_empty_calendar_placeholders_are_not_quote_observations_and_resumption_matches_sparse_input(module):
    dates = pd.bdate_range("2024-01-02", periods=30)
    bars = pd.DataFrame(dict(symbol="SH600000", trade_date=dates, open=10., close=10., volume=100_000.,
                             paused=False, buy_blocked=False, sell_blocked=False))
    paused = bars.trade_date.isin(dates[21:25])
    bars.loc[paused, ["open", "close", "volume"]] = float("nan")
    bars.loc[paused, "paused"] = True
    plans = [dict(execution_date=dates[20], observation_date=dates[19], weights={"SH600000": .5}),
             dict(execution_date=dates[25], observation_date=dates[24], weights={})]
    kwargs = dict(initial_cash=10_000., commission=0., min_commission=0., slippage=0., asset_type="stock")
    represented = module.STRICT.ACCOUNT.run_account(bars, dates, plans, **kwargs)
    assert represented["orders"].query("side == 'sell'").filled_shares.eq(0).all()
    corrected = module.drop_empty_quote_rows(bars)
    assert len(corrected) == len(bars) - 4
    actual = module.STRICT.ACCOUNT.run_account(corrected, dates, plans, **kwargs)
    reference = module.STRICT.ACCOUNT.run_account(bars.loc[~paused], dates, plans, **kwargs)
    for key in actual:
        if isinstance(actual[key], pd.DataFrame):
            pd.testing.assert_frame_equal(actual[key], reference[key], check_exact=True)
        else:
            assert actual[key] == reference[key]
    assert actual["trades"].iloc[-1].trade_date == dates[25]
    assert actual["trades"].iloc[-1].filled_shares == 500
    assert actual["equity"].trade_date.tolist() == list(dates)
    suspended = actual["holdings"].query("trade_date >= @dates[21] and trade_date <= @dates[24]")
    assert len(suspended) == 4 and suspended.stale_quote.all() and suspended.shares.eq(500).all()


def test_quote_with_unknown_volume_and_zero_real_volume_are_retained(module):
    dates = pd.bdate_range("2024-01-02", periods=25)
    bars = pd.DataFrame(dict(symbol="SH600000", trade_date=dates, open=10., close=10., volume=100_000.,
                             paused=False, buy_blocked=False, sell_blocked=False))
    bars.loc[10, "volume"] = float("nan")
    bars.loc[11, "volume"] = 0.
    corrected = module.drop_empty_quote_rows(bars)
    assert len(corrected) == len(bars) and pd.isna(corrected.loc[10, "volume"])
    assert corrected.loc[11, "volume"] == 0.
    plan = dict(execution_date=dates[20], observation_date=dates[19], weights={"SH600000": .5})
    result = module.STRICT.ACCOUNT.run_account(corrected, dates[:21], [plan], asset_type="stock")
    assert result["trades"].empty and result["orders"].reason.eq("missing_lag_volume").all()


def test_quote_compaction_does_not_use_current_day_volume_for_open_budget(module):
    dates = pd.bdate_range("2024-01-02", periods=22)
    bars = pd.DataFrame(dict(symbol="SH600000", trade_date=dates, open=10., close=10., volume=100_000.,
                             paused=False, buy_blocked=False, sell_blocked=False))
    plan = dict(execution_date=dates[20], observation_date=dates[19], weights={"SH600000": .9})
    fills = []
    for current_volume in (10_000., 1_000_000_000.):
        changed = bars.copy(); changed.loc[changed.trade_date.eq(dates[20]), "volume"] = current_volume
        result = module.STRICT.ACCOUNT.run_account(module.drop_empty_quote_rows(changed), dates[:21], [plan],
            asset_type="stock", initial_cash=100_000., max_adv=.01)
        fills.append(result["trades"].iloc[0].filled_shares)
    assert fills == [1000, 1000]
