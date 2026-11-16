"""首批16输入物化的完整网格、独立时点和资格边界；不计算IC。"""

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from quant_research.factors.experiment import load_experiment
from quant_research.factors.input_cache import CachedIncome
from quant_research.factors.market import SymbolMarketInputs
from quant_research.data.contracts import DatasetManifest, QualityGrade
from quant_research.data.store import ResearchDataStore


ROOT = Path(__file__).resolve().parents[1]
PATH = ROOT / "studies/factor-research/build_initial_panel.py"
SYMBOL = "SH600000"
TZ = "Asia/Shanghai"


def module():
    spec = importlib.util.spec_from_file_location("initial_factor_panel_test", PATH)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


def fixture():
    dates = pd.bdate_range("2023-01-02", periods=400)
    observed = dates[[252, 272, 392]]
    quotes = pd.DataFrame(dict(symbol=SYMBOL, trade_date=dates, raw_close=10., raw_open=10.,
        volume=0., amount=np.arange(400) + 1.,
        available_at=dates.tz_localize(TZ) + pd.Timedelta(hours=16)))
    context = pd.DataFrame(dict(symbol=SYMBOL, observation_date=dates, turnover=.01,
        turnover_available_at=dates.tz_localize(TZ) + pd.Timedelta(hours=16), total_market_cap=1000.,
        total_market_cap_source="synthetic-dated-cap", industry_code="industry",
        is_st=True, listing_age_sessions=1., reported_paused=False))
    income = [dict(ts_code="600000.SH", report_type="1", comp_type="1", end_date="20221231",
        ann_date="20230401", f_ann_date="20230401", n_income_attr_p=100., n_income=120.,
        revenue=1000., operate_profit=200., oper_cost=600., source_ref="synthetic-income")]
    return dates, observed, SymbolMarketInputs(quotes, context, {"synthetic": True}), income


def build(*, change=None, events=None, scope="ordinary_a_share", members=None):
    dates, observed, market, income = fixture()
    if change:
        change(market)
    result = module().materialize_symbol(SYMBOL, market, observed, dates,
        load_experiment().factors, income_records=income, barriers=[],
        events=events or dict(actions=[], unresolved=[], lifecycle=[]),
        instrument_scope=scope, members=np.ones(len(observed), dtype=bool) if members is None else members,
        as_of=dates[-1].tz_localize(TZ) + pd.Timedelta(hours=16))
    return result, dates, observed


def test_registered_anchor_generates_fixed_stride_and_exact_252_session_warmup():
    study = module()
    experiment = load_experiment()
    dates = pd.bdate_range("2014-01-02", "2026-10-23")
    observed = study.observation_dates(dates, experiment.contract)
    assert observed[0] >= pd.Timestamp("2018-01-02")
    assert observed[-1] <= pd.Timestamp("2026-10-23")
    assert np.diff(dates.get_indexer(observed)).tolist() == [20]*(len(observed)-1)
    assert dates.get_loc(observed[0]) % 20 == 0
    needed = study.required_start(dates, observed, experiment.factors)
    assert dates.get_loc(observed[0]) - dates.get_loc(needed) == 252
    with pytest.raises(ValueError, match="warmup"):
        study.required_start(dates[dates >= observed[0]], observed, experiment.factors)


def test_features_labels_context_are_separate_complete_grids_not_a_48_fold_join():
    out, _, observed = build()
    assert len(out["features"]) == 16*len(observed)
    assert len(out["labels"]) == 3*len(observed)
    assert len(out["context"]) == len(observed)
    assert set(out["labels"].horizon) == {5, 20, 60}
    assert not out["features"].duplicated(["symbol", "forecast_date", "factor_id"]).any()
    assert not out["labels"].duplicated(["symbol", "forecast_date", "horizon"]).any()
    assert "gross_return" not in out["features"] and "factor_id" not in out["labels"]
    assert out["labels"].status.eq("not_matured").sum() == 2
    assert out["audit"]["arithmetic"]["verified_rows"] == 7
    assert len(out["financial"]) == 3 and len(out["financial_lineage"]) >= 3
    assert out["context"].common16_feature_eligible.iloc[0]


def test_price_information_timing_never_contaminates_amount_or_turnover_inputs():
    _, observed, _, _ = fixture()
    events = dict(actions=[dict(symbol=SYMBOL, ex_date=observed[0],
        record_date=pd.bdate_range(end=observed[0], periods=2)[0],
        cash_per_share=0., share_multiplier=1., source_ref="synthetic-action",
        source_publication_at=observed[0].tz_localize(TZ) + pd.Timedelta(hours=20))],
        unresolved=[], lifecycle=[])
    out, _, _ = build(events=events)
    features = out["features"].set_index(["forecast_date", "factor_id"])
    for factor in ("amount_level_20", "amount_cv_20", "turnover_level_20", "turnover_cv_20"):
        row = features.loc[(observed[0], factor)]
        assert row.available_at == observed[0].tz_localize(TZ) + pd.Timedelta(hours=16)
        assert row.feature_status == "ok"
    assert features.loc[(observed[0], "return_20"), "available_at"].hour == 20
    assert features.loc[(observed[0], "amihud_20"), "available_at"].hour == 20


def test_dated_reported_turnover_can_remain_known_when_raw_quote_batch_is_missing():
    def missing_quote_time(market):
        market.bars.loc[230:252, "available_at"] = pd.NaT
    out, _, observed = build(change=missing_quote_time)
    features = out["features"].set_index(["forecast_date", "factor_id"])
    assert features.loc[(observed[0], "turnover_level_20"), "feature_status"] == "ok"
    assert features.loc[(observed[0], "turnover_level_20"), "available_at"].hour == 16
    assert not features.loc[(observed[0], "amount_level_20"), "feature_eligible"]


def test_nan_economic_break_blocks_long_price_windows_without_dropping_rows():
    dates, observed, _, _ = fixture()
    out, _, _ = build(events=dict(actions=[], lifecycle=[], unresolved=[dict(symbol=SYMBOL,
        ex_date=dates[220], reasons=["unknown-gross-terms"])]))
    features = out["features"].set_index(["forecast_date", "factor_id"])
    assert pd.isna(features.loc[(observed[0], "return_252"), "value"])
    assert pd.isna(features.loc[(observed[0], "volatility_63"), "value"])
    assert features.loc[(observed[0], "amount_level_20"), "feature_status"] == "ok"
    assert features.loc[(observed[0], "return_20"), "feature_status"] == "ok"


def test_first_seed_on_ex_close_uses_prior_calendar_key_without_inventing_a_prior_quote():
    study = module()
    dates, _, market, income = fixture()
    observed = dates[[302, 322, 392]]
    market.bars.drop(index=range(50), inplace=True)
    events = dict(actions=[dict(symbol=SYMBOL, ex_date=dates[50], record_date=dates[49],
        cash_per_share=1., share_multiplier=1., source_ref="synthetic-action")], unresolved=[], lifecycle=[])
    out = study.materialize_symbol(SYMBOL, market, observed, dates, load_experiment().factors,
        income_records=income, barriers=[], events=events, instrument_scope="ordinary_a_share",
        members=[True]*3, as_of=dates[-1].tz_localize(TZ)+pd.Timedelta(hours=16))
    row = out["features"].set_index(["forecast_date", "factor_id"]).loc[(observed[0], "return_252")]
    assert row.feature_status == "ok" and row.value == 0.
    assert out["audit"]["total_return"]["action_audit"][0]["status"] == "ok"


def test_exact_observation_cap_and_financial_field_metadata_are_not_forward_filled():
    def missing_cap(market):
        market.context.loc[252, "total_market_cap"] = np.nan
    out, _, observed = build(change=missing_cap)
    features = out["features"].set_index(["forecast_date", "factor_id"])
    assert pd.isna(features.loc[(observed[0], "earnings_yield_ttm"), "value"])
    assert features.loc[(observed[0], "operating_margin_ttm"), "value"] == .2
    assert features.loc[(observed[1], "earnings_yield_ttm"), "value"] == .1
    assert not out["context"].common16_feature_eligible.iloc[0]


def test_st_new_age_zero_volume_and_nonmember_are_described_without_hidden_admission_filter():
    out, _, _ = build(members=np.zeros(3, dtype=bool))
    assert out["features"].feature_eligible.all()
    assert out["context"].is_st.all() and out["context"].listing_age_sessions.eq(1).all()
    assert not out["context"].cohort_eligible.any()
    assert out["labels"].loc[out["labels"].matured, "status"].eq("ok").all()


def test_cdr_keeps_all_rows_blocked_and_never_calculates_ordinary_unit_wealth(monkeypatch):
    import quant_research.factors.labels as labels
    monkeypatch.setattr(labels, "_unit_wealth", lambda *args, **kwargs: pytest.fail("ordinary wealth called"))
    out, _, _ = build(scope="cdr")
    assert len(out["features"]) == 48 and len(out["labels"]) == 9
    assert out["features"].feature_status.eq("unsupported_instrument_units").all()
    assert out["features"].value.isna().all()
    assert str(out["features"].available_at.dtype) == "datetime64[ns, Asia/Shanghai]"
    assert out["labels"].status.eq("blocked").all()
    assert out["labels"].gross_return.isna().all()
    assert not out["context"].ordinary_a_share.any()


def test_full_cache_scope_and_prewarmup_boundaries_are_hard_gates():
    study = module()
    audit = dict(request_scope_complete=True, requested_report_types=["1", "4", "5"])
    gross = dict(period=dict(start="2016-12-01", end="2026-10-23"))
    study.validate_input_scope(audit, gross, pd.Timestamp("2016-12-22"), pd.Timestamp("2026-10-23"))
    with pytest.raises(ValueError, match="complete"):
        study.validate_input_scope(dict(audit, request_scope_complete=False), gross,
            pd.Timestamp("2016-12-22"), pd.Timestamp("2026-10-23"))
    with pytest.raises(ValueError, match="1/4/5"):
        study.validate_input_scope(dict(audit, requested_report_types=["1", "4"]), gross,
            pd.Timestamp("2016-12-22"), pd.Timestamp("2026-10-23"))
    with pytest.raises(ValueError, match="warmup"):
        study.validate_input_scope(audit, dict(period=dict(start="2017-01-01", end="2026-10-23")),
            pd.Timestamp("2016-12-22"), pd.Timestamp("2026-10-23"))


def test_instrument_identity_requires_historical_cohort_and_stock_master_not_code_prefix():
    study = module()
    stocks = {"SZ302132", "SH689009", "SH600000"}
    historical = {"SZ302132", "SH689009"}
    assert study.instrument_scope("SZ302132", stocks, historical) == "ordinary_a_share"
    assert study.instrument_scope("SH689009", stocks, historical) == "cdr"
    assert study.instrument_scope("SH600000", stocks, historical) == "unrecognized_instrument_scope"


def test_partition_output_roundtrips_without_repeating_label_horizons_in_features(tmp_path):
    out, _, _ = build()
    study = module()
    manifest = study.write_partition(tmp_path, SYMBOL, out)
    assert set(manifest["artifacts"]) == {"features", "labels", "context", "financial", "financial_lineage", "source_audit"}
    features = pd.read_parquet(tmp_path / "partitions/symbol=SH600000/features.parquet")
    labels = pd.read_parquet(tmp_path / "partitions/symbol=SH600000/labels.parquet")
    assert len(features) == 48 and len(labels) == 9
    assert all(not Path(item["path"]).is_absolute() for item in manifest["artifacts"].values())


def test_materialize_entry_checks_complete_scope_before_market_then_writes_input_only_partitions(tmp_path, monkeypatch):
    study = module()
    dates = pd.bdate_range("2014-01-02", "2026-10-23")
    qlib = tmp_path / "qlib"
    (qlib / "calendars").mkdir(parents=True)
    (qlib / "instruments").mkdir()
    (qlib / "calendars/day.txt").write_text("\n".join(dates.strftime("%Y-%m-%d")))
    for name in ("csi300.txt", "csi500.txt"):
        (qlib / "instruments" / name).write_text("sh600000\t2014-01-02\t2026-10-23\n")
    gross = tmp_path / "gross"
    gross.mkdir()
    (gross / "summary.json").write_text("{}")
    gross_summary = dict(period=dict(start="2016-01-01", end="2026-10-23"))
    monkeypatch.setattr(study, "_gross_bundle", lambda *args: (gross_summary,
        dict(actions=[], unresolved=[], lifecycle=[])))
    cache = CachedIncome(tuple(fixture()[3]), dict(request_scope_complete=False,
        requested_report_types=["1", "4", "5"], input_version="synthetic-version"))
    requested_types, calls = [], []

    def load(*args, **kwargs):
        requested_types.append(kwargs["report_types"])
        return cache

    def read(symbol, **kwargs):
        calls.append(symbol)
        selected = dates[(dates >= kwargs["start"]) & (dates <= kwargs["end"])]
        quotes = pd.DataFrame(dict(symbol=symbol, trade_date=selected, raw_close=10., raw_open=10.,
            volume=0., amount=100., available_at=selected.tz_localize(TZ)+pd.Timedelta(hours=16)))
        context = pd.DataFrame(dict(symbol=symbol, observation_date=selected, turnover=.01,
            turnover_available_at=quotes.available_at, total_market_cap=1000., industry_code="industry"))
        return SymbolMarketInputs(quotes, context, {"synthetic": True})

    monkeypatch.setattr(study, "load_cached_income", load)
    monkeypatch.setattr(study, "read_symbol_market", read)
    with pytest.raises(ValueError, match="complete"):
        study.materialize(tmp_path / "output", gross, qlib_root=qlib, symbols=[SYMBOL])
    assert not calls
    cache.audit["request_scope_complete"] = True
    store = ResearchDataStore(tmp_path / "store")
    master = pd.DataFrame(dict(symbol=[SYMBOL], asset_type=["stock"]))
    files = [store.write_parquet("security_master", master)]
    store.write_manifest(DatasetManifest(schema_version=1, dataset="security_master", provider="synthetic",
        quality_grade=QualityGrade.B, row_count=1, columns=list(master), data_files=files))
    summary = study.materialize(tmp_path / "output", gross, qlib_root=qlib, symbols=[SYMBOL], store=store)
    assert requested_types == [("1", "4", "5")]*2 and calls == [SYMBOL]
    assert summary["requested_scope"] == "explicit-source-subset"
    assert summary["feature_rows"] == summary["observations"]*16
    assert summary["label_rows"] == summary["observations"]*3
    assert summary["cohort_coverage"]["ordinary_member_rows"] == summary["observations"]
    assert not summary["computed_ic"] and not summary["computed_models"]
    assert not (tmp_path / "output/panel.parquet").exists()
    assert len(summary["partitions"]) == 1
