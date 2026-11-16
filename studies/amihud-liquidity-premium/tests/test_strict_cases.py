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


@pytest.mark.parametrize("variant,phase", [("baseline", 5), ("industry_cap", 0)])
def test_stage_only_accepts_two_original_phase_zero_cases(module, tmp_path, variant, phase):
    with pytest.raises(ValueError):
        module.run_case(toy(module), variant, tmp_path / "bad", phase=phase)
