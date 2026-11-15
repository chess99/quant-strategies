"""原始市场输入的单位、完整日期网格与当日来源，不计算因子或收益。"""

import numpy as np
import pandas as pd
import pytest

from quant_research.data.contracts import DatasetManifest, QualityGrade
from quant_research.data.store import ResearchDataStore
from quant_research.factors.market import read_symbol_market


SYMBOL = "SZ302132"


def save(store, name, frame, *, quality="B", partition=True):
    files = (store.write_partitioned_parquet(name, frame, ["symbol"], "data.parquet")
             if partition else [store.write_parquet(name, frame)])
    store.write_manifest(DatasetManifest(schema_version=1, dataset=name, provider="synthetic",
        quality_grade=QualityGrade(quality), row_count=len(frame), columns=list(frame),
        data_files=files))
    return files


def fixture(tmp_path, *, optional=True):
    dates = pd.bdate_range("2023-06-05", periods=6)
    root = tmp_path / "qlib"
    directory = root / "features" / SYMBOL.lower()
    directory.mkdir(parents=True)
    (root / "calendars").mkdir()
    (root / "calendars/day.txt").write_text("\n".join(dates.strftime("%Y-%m-%d")) + "\n")
    factor = np.array([.5, .5, 1., 1., .25, .25])
    raw_close = np.array([10.11, 10.22, 10.33, 10.44, 10.55, 10.66])
    raw_volume = np.array([1000., 0., 3000., 4000., 5000., 6000.])
    values = dict(close=raw_close*factor, open=(raw_close-.01)*factor,
        high=(raw_close+.02)*factor, low=(raw_close-.02)*factor,
        volume=raw_volume/factor/100, amount=np.arange(1, 7)*10., factor=factor)
    for name, data in values.items():
        np.asarray([0., *data], dtype="<f4").tofile(directory / (name + ".day.bin"))
    store = ResearchDataStore(tmp_path / "store")
    if optional:
        cap = pd.DataFrame(dict(symbol=SYMBOL, trade_date=dates,
            market_cap=np.arange(6)*100.+1000., circulating_market_cap=500.,
            total_shares=1000., circulating_shares=100_000., source="valuation", quality_grade="B"))
        cap = cap.loc[~cap.trade_date.eq(dates[1])].copy()
        cap.loc[cap.trade_date.eq(dates[-1]), "circulating_shares"] = np.nan
        save(store, "daily_valuation", cap)
        turn = pd.DataFrame(dict(symbol=SYMBOL, trade_date=dates[:3],
            turn=[1.25, 0., np.nan], circulating_shares=200_000., circulating_market_cap=999.))
        save(store, "daily_turnover", turn)
        state = pd.DataFrame(dict(symbol=SYMBOL, trade_date=dates[:3], paused=[False, True, False],
            is_st=[True, False, False], status_source="qlib-community-cn/derived", status_quality="C",
            st_source="dated-st-reference", st_quality="B", limit_source="daily-rule", limit_quality="C",
            high_limit=11., low_limit=9., no_price_limit=False))
        save(store, "daily_market_state", state, quality="C")
        industry = pd.DataFrame(dict(symbol=SYMBOL,
            classification=["sw_l1", "sw_l1", "eastmoney-current-proxy"],
            industry_code=["100000", "200000", "999999"],
            start_date=[dates[2], dates[4], dates[0]], end_date=[dates[3], dates[-1], dates[-1]],
            source=["historical-sw", "historical-sw", "current-only"], quality_grade=["B", "B", "C"]))
        save(store, "industry_membership", industry)
        master = pd.DataFrame(dict(symbol=[SYMBOL], listing_date=[dates[2]], asset_type=["stock"],
            active_at_source_end=[False], delisting_date=[dates[4]], source=["master"], quality_grade=["B"]))
        save(store, "security_master", master, partition=False)
    return dates, root, store, raw_close, raw_volume


def read(setup, **kwargs):
    dates, root, store, _, _ = setup
    return read_symbol_market(SYMBOL, store=store, qlib_root=root, calendar=dates,
                              start=kwargs.pop("start", dates[0]), end=kwargs.pop("end", dates[-1]), **kwargs)


def test_original_price_share_amount_units_and_proxy_name_are_explicit(tmp_path):
    setup = fixture(tmp_path)
    dates, _, store, expected_close, expected_volume = setup
    # 普通持有人倍率不参与原始行情单位重建。
    save(store, "corporate_actions", pd.DataFrame(dict(symbol=[SYMBOL], share_multiplier=[99.])))
    result = read(setup)
    assert result.bars.raw_close.tolist() == expected_close.tolist()
    assert result.bars.volume.tolist() == expected_volume.tolist()
    assert result.bars.amount.tolist() == [10000., 20000., 30000., 40000., 50000., 60000.]
    assert result.bars.available_at.eq(dates.tz_localize("Asia/Shanghai") + pd.Timedelta(hours=16)).all()
    assert "adjusted_close_proxy" in result.bars and "total_return_close" not in result.bars
    assert not result.source_audit["computed_total_return_index"]
    assert result.source_audit["caller_identity_required"]
    assert "corporate_actions" not in result.source_audit["datasets"]


def test_returned_date_columns_are_independent_and_can_join_for_daily_features(tmp_path):
    result = read(fixture(tmp_path))
    assert "trade_date" in result.bars and "observation_date" not in result.bars
    assert "observation_date" in result.context and "trade_date" not in result.context
    joined = result.bars.merge(result.context[["observation_date", "turnover"]],
        left_on="trade_date", right_on="observation_date", how="left", validate="one_to_one")
    assert len(joined) == 6
    assert joined.trade_date.equals(joined.observation_date)


def test_exact_context_turnover_percent_and_share_fallback_do_not_fill_total_cap(tmp_path):
    result = read(fixture(tmp_path)); c = result.context
    assert c.turnover.iloc[0] == .0125
    assert c.turnover.iloc[1] == 0.
    assert c.turnover.iloc[2] == .03
    assert c.turnover.iloc[4] == .05
    assert pd.isna(c.turnover.iloc[5])
    assert c.turnover_source.iloc[0] == "daily_turnover_percent"
    assert c.turnover_source.iloc[4] == "raw_volume_over_exact_circulating_shares"
    assert pd.isna(c.total_market_cap.iloc[1])
    assert c.circulating_market_cap.iloc[1] == 999.
    assert c.circulating_shares.iloc[1] == 200_000.
    assert c.total_market_cap.iloc[0] == 1000.


def test_historical_industry_and_reported_states_are_descriptions_not_admission(tmp_path):
    setup = fixture(tmp_path); result = read(setup); c = result.context
    assert c.industry_code.iloc[:2].isna().all()
    assert c.industry_code.iloc[2:].tolist() == ["100000", "100000", "200000", "200000"]
    assert c.reported_paused.iloc[1]
    assert c.status_quality.iloc[1] == "C"
    assert c.status_source.iloc[1] == "qlib-community-cn/derived"
    assert pd.isna(c.reported_paused.iloc[-1])
    assert len(c) == 6 and len(result.bars) == 6
    assert c.listing_age_sessions.iloc[:2].isna().all()
    assert c.listing_age_sessions.iloc[2] == 0 and c.listing_age_sessions.iloc[-1] == 3
    assert not {"eligible", "screen_eligible", "paused_at_open", "tradable"} & set(c)
    assert result.source_audit["state_timing"] == "reported_end_of_day_not_open_known"


def test_missing_optional_manifests_preserve_complete_grid_and_missing_values(tmp_path):
    result = read(fixture(tmp_path, optional=False))
    assert len(result.bars) == len(result.context) == 6
    assert result.context.total_market_cap.isna().all()
    assert result.context.turnover.isna().all()
    assert result.context.industry_code.isna().all()
    assert result.source_audit["datasets"]["daily_valuation"]["status"] == "missing_manifest"


@pytest.mark.parametrize("damage", ["missing", "modified"])
def test_declared_selected_source_missing_or_wrong_hash_is_a_hard_failure(tmp_path, damage):
    setup = fixture(tmp_path); store = setup[2]
    path = store.root / store.read_manifest("daily_valuation")["data_files"][0]["path"]
    if damage == "missing":
        path.unlink()
    else:
        path.write_bytes(b"not-the-accepted-parquet")
    with pytest.raises(ValueError, match="declared|SHA"):
        read(setup)


def test_unrelated_partition_is_not_read_and_undeclared_file_is_not_guessed(tmp_path):
    setup = fixture(tmp_path, optional=False); store = setup[2]; dates = setup[0]
    files = save(store, "daily_valuation", pd.DataFrame(dict(symbol=["SH600000"],
        trade_date=[dates[0]], market_cap=[123.])))
    (store.root / files[0]["path"]).unlink()
    store.write_parquet("daily_valuation", pd.DataFrame(dict(symbol=[SYMBOL],
        trade_date=[dates[0]], market_cap=[999.])), filename="symbol=" + SYMBOL + "/data.parquet")
    result = read(setup)
    assert result.context.total_market_cap.isna().all()
    assert result.source_audit["datasets"]["daily_valuation"]["status"] == "missing_declared_symbol_partition"


def test_duplicate_daily_values_and_overlapping_historical_industries_are_rejected(tmp_path):
    setup = fixture(tmp_path); store = setup[2]; dates = setup[0]
    save(store, "daily_valuation", pd.DataFrame(dict(symbol=[SYMBOL]*2,
        trade_date=[dates[0]]*2, market_cap=[1., 2.])))
    with pytest.raises(ValueError, match="duplicate"):
        read(setup)
    save(store, "daily_valuation", pd.DataFrame(dict(symbol=[SYMBOL], trade_date=[dates[0]], market_cap=[1.])))
    save(store, "industry_membership", pd.DataFrame(dict(symbol=[SYMBOL]*2, classification="sw_l1",
        industry_code=["100000", "200000"], start_date=[dates[0], dates[1]],
        end_date=[dates[-1]]*2, source="history", quality_grade="B")))
    with pytest.raises(ValueError, match="overlapping"):
        read(setup)


def test_future_data_changes_do_not_change_earlier_requested_market_values(tmp_path):
    setup = fixture(tmp_path); dates, root, store, _, _ = setup
    before = read(setup, end=dates[2])
    frame = pd.read_parquet(store.root / store.read_manifest("daily_valuation")["data_files"][0]["path"])
    frame.loc[frame.trade_date.gt(dates[2]), ["market_cap", "circulating_shares"]] = 1e20
    save(store, "daily_valuation", frame)
    path = root / "features" / SYMBOL.lower() / "close.day.bin"
    data = np.fromfile(path, dtype="<f4"); data[4:] = 1e20; data.tofile(path)
    after = read(setup, end=dates[2])
    pd.testing.assert_frame_equal(before.bars, after.bars)
    pd.testing.assert_frame_equal(before.context, after.context)


def test_bad_factor_preserves_amount_and_does_not_invent_prices_or_volume(tmp_path):
    setup = fixture(tmp_path); path = setup[1] / "features" / SYMBOL.lower() / "factor.day.bin"
    values = np.fromfile(path, dtype="<f4"); values[2] = 0.; values.tofile(path)
    result = read(setup)
    assert pd.isna(result.bars.raw_close.iloc[1]) and pd.isna(result.bars.volume.iloc[1])
    assert result.bars.amount.iloc[1] == 20000.
    assert len(result.bars) == 6


def test_provider_calendar_alignment_and_date_only_range_are_checked(tmp_path):
    setup = fixture(tmp_path); dates = setup[0]
    with pytest.raises(ValueError, match="calendar"):
        read_symbol_market(SYMBOL, store=setup[2], qlib_root=setup[1],
            calendar=dates+pd.Timedelta(days=1), start=dates[0], end=dates[-1])
    with pytest.raises(ValueError, match="date-only"):
        read(setup, start=dates[0]+pd.Timedelta(hours=12))


def test_same_store_reuses_manifest_index_but_rechecks_selected_partition_hash(tmp_path, monkeypatch):
    setup = fixture(tmp_path); store = setup[2]
    original = store.read_manifest
    calls = {}
    def counted(name):
        calls[name] = calls.get(name, 0)+1
        return original(name)
    monkeypatch.setattr(store, "read_manifest", counted)
    read(setup); read(setup)
    assert calls == {name: 1 for name in ["daily_valuation", "daily_turnover",
        "daily_market_state", "industry_membership", "security_master"]}
    path = store.root / original("daily_valuation")["data_files"][0]["path"]
    path.write_bytes(b"mutated-after-first-read")
    with pytest.raises(ValueError, match="SHA"):
        read(setup)
