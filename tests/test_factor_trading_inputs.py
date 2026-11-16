"""执行与风险输入接线；只验合成输入、来源和观察资格，不计算账户成绩。"""

import copy
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from quant_research.factors.market import SymbolMarketInputs


ROOT = Path(__file__).resolve().parents[1]
PATH = ROOT / "studies/factor-research/build_trading_inputs.py"
SYMBOL = "SH600000"
DATES = pd.bdate_range("2022-08-01", periods=200)
START, END = DATES[80], DATES[-1]


def module():
    spec = importlib.util.spec_from_file_location("factor_trading_input_test", PATH)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


def fixture():
    bars = pd.DataFrame(dict(symbol=SYMBOL, trade_date=DATES, raw_open=10., raw_high=10.1,
        raw_low=9.9, raw_close=10., volume=1000., amount=10000., provider_factor=1.,
        available_at=DATES.tz_localize("Asia/Shanghai")+pd.Timedelta(hours=16)))
    state = pd.DataFrame(dict(symbol=SYMBOL, observation_date=DATES,
        reported_paused=False, is_st=False, high_limit=11., low_limit=9., no_price_limit=False,
        status_source="qlib-community-cn/derived", status_quality="C", st_quality="B", limit_quality="B",
        st_source="dated-stock-state", limit_source="dated-stock-state"))
    observed = DATES[[80, 100, 120, 140]]
    context = pd.DataFrame(dict(symbol=SYMBOL, forecast_date=observed, cohort_eligible=True,
        common16_feature_eligible=True, industry="industry", is_st=False, st_quality="B"))
    return SymbolMarketInputs(bars, state, {"synthetic": True}), context


def build(*, native_actions=None, gross=None, change=None, scope="ordinary_a_share", pauses=()):
    study = module()
    market, context = fixture()
    if change:
        change(market, context)
    return study.materialize_symbol(SYMBOL, market, context, DATES,
        native_actions=native_actions if native_actions is not None else pd.DataFrame(),
        gross_events=gross or dict(actions=[], unresolved=[], lifecycle=[]),
        security=SimpleNamespace(listing_date=DATES[70]), instrument_scope=scope,
        bar_start=DATES[17], risk_start=DATES[0], start=START, end=END, pause_events=pauses)


def test_execution_grid_ignores_legacy_age_amount_screen_and_has_at_least63_warmup():
    result = build()
    bars = result["bars"]
    assert len(bars) == len(DATES[17:])
    assert bars.trade_date.min() == DATES[17]
    assert bars.loc[bars.trade_date.lt(START)].shape[0] == 63
    assert bars.open.eq(10.).all() and bars.volume.eq(1000.).all()
    assert "screen_eligible" not in bars and "amount_med20_lag" not in bars and "listing_sessions_lag" not in bars
    assert bars.buy_blocked.eq(False).all()
    assert result["context"].buy_allowed.all()


def test_observation_qualification_uses_only_frozen_context_and_known_false_quality_st():
    _, context = fixture()
    context.loc[0, "common16_feature_eligible"] = False
    context.loc[1, "st_quality"] = "C"
    context.loc[2, "industry"] = None
    context.loc[3, "is_st"] = True
    assert not module().observation_context(context, start=START, end=END).buy_allowed.any()
    context.loc[3, "is_st"] = False
    assert module().observation_context(context, start=START, end=END).buy_allowed.tolist() == [False, False, False, True]


def test_execution_state_stays_unknown_and_end_of_day_pause_is_not_preopen_pause():
    def change(market, context):
        market.context.loc[90, "reported_paused"] = True
        market.context.loc[91, "st_quality"] = "C"
    bars = build(change=change)["bars"].set_index("trade_date")
    assert not bars.loc[DATES[90], "paused"]
    assert bars.loc[DATES[90], "buy_blocked"] == False
    assert pd.isna(bars.loc[DATES[91], "buy_blocked"])
    assert not bars.loc[DATES[91], "state_known"]


def test_native_action_repairs_do_not_change_frozen_model_risk_action_basis():
    study = module()
    gross = dict(actions=[dict(symbol=SYMBOL, ex_date=DATES[90], record_date=DATES[89],
        cash_per_share=1., share_multiplier=1., source_ref="frozen-risk-action")], unresolved=[], lifecycle=[])
    native = study.modules()["market"]._action_fields(pd.DataFrame([dict(symbol=SYMBOL,
        ex_date=DATES[90], record_date=DATES[89], cash_per_share=999., share_multiplier=1.,
        pay_date=DATES[90], share_available_date=None, source_ref="new-execution-only-document")]))

    def price_drop(market, context):
        market.bars.loc[market.bars.trade_date.ge(DATES[90]), "raw_close"] = 9.
    first = build(native_actions=native, gross=gross, change=price_drop)
    native.loc[:, "cash_per_share"] = 0.
    second = build(native_actions=native, gross=gross, change=price_drop)
    pd.testing.assert_frame_equal(first["risk"], second["risk"])
    assert first["risk"].set_index("trade_date").loc[DATES[90], "daily_return"] == pytest.approx(0.)


def test_gross_unresolved_nan_break_survives_daily_returns_without_forward_fill():
    result = build(gross=dict(actions=[], lifecycle=[], unresolved=[dict(symbol=SYMBOL,
        ex_date=DATES[90], record_date=DATES[89], reasons=["unknown-amount"])]))
    risk = result["risk"].set_index("trade_date")
    assert risk.loc[DATES[90:92], "daily_return"].isna().all()
    assert risk.loc[DATES[89], "segment_id"] != risk.loc[DATES[92], "segment_id"]
    assert risk.loc[DATES[92], "daily_return"] == 0.


def test_absent_native_quotes_are_removed_but_context_and_risk_source_grid_remain_complete():
    def no_quotes(market, context):
        market.bars.loc[:, ["raw_open", "raw_close", "raw_high", "raw_low", "volume", "amount"]] = np.nan
    result = build(change=no_quotes)
    assert result["bars"].empty
    assert result["audit"]["native_state_audit"]["all_nan_quote_placeholders_removed"] == len(DATES[17:])
    assert len(result["context"]) == 4 and len(result["risk"]) == len(DATES[17:])
    assert result["risk"].daily_return.isna().all()
    cdr = build(scope="cdr")
    assert cdr["risk"].daily_return.isna().all()
    assert cdr["risk"].status.eq("unsupported_instrument_units").all()


def test_absent_placeholder_representation_is_equivalent_only_for_native_quotes():
    def placeholder(market, context):
        market.bars.loc[90, ["raw_open", "raw_close", "volume"]] = np.nan

    def omitted(market, context):
        market.bars.drop(index=90, inplace=True)

    full, absent = build(change=placeholder), build(change=omitted)
    pd.testing.assert_frame_equal(full["bars"], absent["bars"])
    pd.testing.assert_series_equal(full["risk"].daily_return, absent["risk"].daily_return)
    assert len(full["risk"]) == len(DATES[17:])


def test_real_zero_volume_and_quoted_unknown_volume_are_retained_and_native_rejects_unknown_adv():
    def change(market, context):
        market.bars.loc[89, "volume"] = 0.
        market.bars.loc[90, "volume"] = np.nan
    result = build(change=change)
    bars = result["bars"].set_index("trade_date")
    assert bars.loc[DATES[89], "volume"] == 0.
    assert pd.isna(bars.loc[DATES[90], "volume"]) and bars.loc[DATES[90], "open"] == 10.
    spec = importlib.util.spec_from_file_location("trading_input_account_test",
        ROOT/"studies/personal-active-quant/account.py")
    native = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(native)
    account = native.run_account(result["bars"], DATES, [dict(observation_date=DATES[90],
        execution_date=DATES[91], weights={SYMBOL: .5})], initial_cash=10000., asset_type="stock")
    assert account["orders"].reason.eq("missing_lag_volume").all()
    assert account["orders"].filled_shares.eq(0).all()


def test_documented_lifecycle_pauses_change_only_native_execution_not_frozen_risk():
    ordinary = build()
    paused = build(pauses=[dict(symbol=SYMBOL, start_date=DATES[90], end_date=DATES[95],
        source_ref="reviewed-suspension", source_publication_date=DATES[89])])
    bars = paused["bars"].set_index("trade_date")
    assert bars.loc[DATES[90:96], ["paused", "buy_blocked", "sell_blocked"]].eq(True).all().all()
    pd.testing.assert_frame_equal(ordinary["risk"], paused["risk"])


def test_risk_binding_rejects_unaccepted_changed_gross_or_changed_causal_code():
    study = module()
    summary = dict(versions=dict(gross_summary_sha256="gross", calendar_sha256="cal",
        source_sha256={name: name for name in study.RISK_SOURCE_FILES}))
    acceptance = dict(passed=True, summary_sha256="initial", run_signature="run")
    summary["run_signature"] = "run"
    kwargs = dict(summary_sha256="initial", gross_sha256="gross", calendar_sha256="cal",
        risk_source_sha256={name: name for name in study.RISK_SOURCE_FILES})
    study.validate_risk_binding(summary, acceptance, **kwargs)
    for damage in ("acceptance", "gross", "code"):
        accepted, options = copy.deepcopy(acceptance), copy.deepcopy(kwargs)
        if damage == "acceptance":
            accepted["passed"] = False
        elif damage == "gross":
            options["gross_sha256"] = "new-native-source-is-not-frozen-risk"
        else:
            options["risk_source_sha256"][study.RISK_SOURCE_FILES[0]] = "changed-code"
        with pytest.raises(ValueError):
            study.validate_risk_binding(summary, accepted, **options)


def test_registration_projection_restores_only_the_unique_date_not_missing_economics_or_manual_flags():
    study = module()
    adapter = study.modules()["market"]
    ex, record = DATES[90], DATES[89]
    action = adapter._action_fields(pd.DataFrame([dict(symbol=SYMBOL, ex_date=ex,
        record_date=None, pay_date=None, cash_per_share=None, share_multiplier=1.2,
        share_available_date=None, source_ref="local", action_requires_manual_review=True)]))
    version = dict(source_ref="vendor-row", record_date=record.date().isoformat(), raw={"div_proc": "实施"})
    candidate = dict(symbol=SYMBOL, ex_date=ex.date().isoformat(), record_date=None,
        reasons=["missing-record-date", "unknown-cash"], vendor_versions=[version])
    reconciliation = dict(actions=action, unresolved_candidates=[candidate], comparisons=[])
    output = study.project_native_actions(reconciliation, [SYMBOL], DATES, start=START, end=END,
        original_review=dict(events=[]), canonical_review=dict(events=[]), known_dates={}, complex_keys=())
    assert output["actions"].iloc[0].record_date == record
    assert pd.isna(output["actions"].iloc[0].cash_per_share)
    assert output["actions"].iloc[0].action_requires_manual_review
    assert output["unresolved"][0]["record_date"] == record.date().isoformat()
    assert "unknown-cash" in output["unresolved"][0]["reasons"]
    assert candidate["record_date"] is None


def test_supplemental_official_terms_restore_only_exact_reviewed_native_events():
    study=module();adapter=study.modules()['market'];ex,record=DATES[90],DATES[89]
    raw=adapter._action_fields(pd.DataFrame([dict(symbol=SYMBOL,ex_date=ex,record_date=record,
        pay_date=ex,cash_per_share=.1,share_multiplier=1.2,share_available_date=DATES[91],
        stock_bonus_rate=.2,capital_conversion_rate=0.,source_ref='vendor')]))
    terms=dict(cash_per_share=.1,share_multiplier=1.2,record_date=record.date().isoformat(),
        pay_date=ex.date().isoformat(),share_available_date=DATES[91].date().isoformat(),
        stock_bonus_rate=.2,capital_conversion_rate=0.,bonus_tax_par_value_per_share=1.,
        bonus_tax_basis_source_ref='https://official.example/charter.pdf')
    review=dict(changes_strategy_rules=False,entries=[dict(event_key=SYMBOL+'@'+ex.date().isoformat(),
        terms=terms,document=dict(url='https://official.example/action.pdf'))])
    kwargs=dict(start=START,end=END,original_review=dict(events=[]),canonical_review=dict(events=[]),
        known_dates={},complex_keys=(),execution_reviews=[review])
    candidate=dict(symbol=SYMBOL,ex_date=ex.date().isoformat(),reasons=['bonus-tax-basis-missing'])
    result=study.project_native_actions(dict(actions=raw,unresolved_candidates=[candidate],comparisons=[]),
        [SYMBOL],DATES,**kwargs)
    assert result['actions'].iloc[0].bonus_tax_par_value_per_share==1.
    assert result['actions'].iloc[0].bonus_tax_basis_source_ref==terms['bonus_tax_basis_source_ref']
    assert result['unresolved']==[]
    kwargs['execution_reviews']=[dict(review,changes_strategy_rules=True)]
    with pytest.raises(ValueError,match='review'):study.project_native_actions(
        dict(actions=raw,unresolved_candidates=[candidate],comparisons=[]),[SYMBOL],DATES,**kwargs)


def test_flat_artifact_contract_streams_native_scope_and_keeps_execution_successor_out_of_risk(tmp_path, monkeypatch):
    study = module()
    monkeypatch.setattr(study, "START", START.date().isoformat())
    monkeypatch.setattr(study, "END", END.date().isoformat())
    source, gross_dir, qlib, output = (tmp_path/name for name in ("initial", "gross", "qlib", "output"))
    source.mkdir(); gross_dir.mkdir(); (qlib/"calendars").mkdir(parents=True)
    (qlib/"calendars/day.txt").write_text("\n".join(DATES.strftime("%Y-%m-%d")))
    market, context = fixture()
    market.source_audit["qlib"] = dict(fields_sha256={"close": "same-accepted-binary"})
    context_path, audit_path = source/"context.parquet", source/"source-audit.json"
    context.to_parquet(context_path, index=False)
    audit_path.write_text(json.dumps(dict(instrument_scope="ordinary_a_share", market=market.source_audit)))
    for name in ("actions", "unresolved", "lifecycle"):
        (gross_dir/(name+".json")).write_text("[]")
    gross_summary = dict(period=dict(start=DATES[0].date().isoformat(), end=END.date().isoformat()),
        artifacts_sha256={name: study.sha256_file(gross_dir/(name+".json")) for name in ("actions", "unresolved", "lifecycle")})
    (gross_dir/"summary.json").write_text(json.dumps(gross_summary))
    registry = ROOT/"studies/personal-active-quant/inputs/h1-review.json"
    summary = dict(run_signature="synthetic-accepted", observation_grid=dict(needed_warmup_start=DATES[0].isoformat()),
        versions=dict(gross_summary_sha256=study.sha256_file(gross_dir/"summary.json"),
            calendar_sha256=study.sha256_file(qlib/"calendars/day.txt"), symbols_sha256=study.sha256_file(registry),
            source_sha256={name: study.sha256_file(ROOT/name) for name in study.RISK_SOURCE_FILES}),
        partitions=[dict(symbol=SYMBOL, artifacts=dict(context=dict(path=context_path.name,
            sha256=study.sha256_file(context_path), rows=len(context)), source_audit=dict(path=audit_path.name,
            sha256=study.sha256_file(audit_path))))])
    (source/"summary.json").write_text(json.dumps(summary))
    (source/"acceptance.json").write_text(json.dumps(dict(passed=True, run_signature="synthetic-accepted",
        summary_sha256=study.sha256_file(source/"summary.json"), verifier_sha256=study.sha256_file(ROOT/"studies/factor-research/verify_initial_panel.py"))))
    successor = "SH600001"
    master = pd.DataFrame(dict(symbol=[SYMBOL, successor], asset_type="stock", listing_date=DATES[70]))
    monkeypatch.setattr(study, "_dataset", lambda *args: master)
    empty_actions = study.modules()["market"]._action_fields(pd.DataFrame(columns=study.modules()["market"].ACTION_COLUMNS))
    native = dict(actions=empty_actions, unresolved=[dict(symbol=SYMBOL, ex_date=None,
        record_date=None, reasons=["still-unresolved-not-dropped"])], registration=[],
        lifecycle=pd.DataFrame([dict(symbol=SYMBOL, new_symbol=successor, event_date=DATES[90],
            resolution_status="documented-share-exchange")]), documented_exchanges=pd.DataFrame([dict(symbol=SYMBOL,
            new_symbol=successor, exchange_date=DATES[90], resolution_status="documented-share-exchange")]),
        execution_symbols=[SYMBOL, successor], execution_only_symbols=[successor], pause_events=[], audit={}, cache_bindings=[])
    monkeypatch.setattr(study, "_native_sources", lambda *args, **kwargs: native)

    def read(symbol, **kwargs):
        bars = market.bars.assign(symbol=symbol)
        state = market.context.assign(symbol=symbol)
        return SymbolMarketInputs(bars, state, market.source_audit)

    monkeypatch.setattr(study, "read_symbol_market", read)
    from quant_research.data.store import ResearchDataStore
    result = study.materialize(output, source, gross_dir, tmp_path/"ts-cache",
        store=ResearchDataStore(tmp_path/"store"), qlib_root=qlib, symbols=[SYMBOL])
    artifacts = result["artifacts"]
    assert {"native_bars", "risk_returns", "context", "actions", "unresolved_actions", "lifecycle", "documented_exchanges"} <= set(artifacts)
    returns = pd.read_parquet(output/artifacts["risk_returns"]["path"])
    assert list(returns) == [SYMBOL] and returns.index.name == "trade_date"
    assert set(pd.read_parquet(output/artifacts["native_bars"]["path"]).symbol) == {SYMBOL, successor}
    assert result["model_symbols"] == [SYMBOL] and result["execution_only_symbols"] == [successor]
    assert result["model_input_signature"] == "synthetic-accepted"
    assert result["risk_index"]["complete_provider_trading_calendar"]
    assert returns.index.equals(DATES[17:])
    assert result["versions"]["artifact_sha256"] == {name: item["sha256"] for name, item in artifacts.items()}
    assert json.loads((output/artifacts["unresolved_actions"]["path"]).read_text()) == native["unresolved"]
    assert not result["computed_account_returns"] and not result["computed_models"]
