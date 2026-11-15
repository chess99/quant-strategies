"""H1 市场输入的因果性、原始单位和未解决权益边界。"""

import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest


SOURCE = Path(__file__).resolve().parents[1] / "h1_market.py"
SYMBOL = "SH600001"


def module():
    spec = importlib.util.spec_from_file_location("personal_h1_market", SOURCE)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


def fixture(tmp_path):
    root = tmp_path / "quant-research"
    qlib = tmp_path / "qlib"
    dates = pd.bdate_range("2023-01-02", periods=150)
    (qlib / "calendars").mkdir(parents=True)
    (qlib / "calendars/day.txt").write_text("\n".join(dates.strftime("%Y-%m-%d")))
    (qlib / "instruments").mkdir()
    for index in ("csi300", "csi500"):
        (qlib / f"instruments/{index}.txt").write_text(
            f"{SYMBOL}\t{dates[0].date()}\t{dates[-1].date()}\n")
    folder = qlib / "features" / SYMBOL.lower()
    folder.mkdir(parents=True)
    for field, values in {
        "open": np.full(150, 20.), "high": np.full(150, 22.),
        "low": np.full(150, 18.), "close": np.full(150, 20.),
        "volume": np.full(150, 1000.), "amount": np.full(150, 30_000.),
        "factor": np.full(150, 2.),
    }.items():
        np.r_[np.float32(0), values.astype("<f4")].astype("<f4").tofile(
            folder / f"{field}.day.bin")

    def write(dataset, frame, partition=False, quality="B"):
        rel = f"normalized/{dataset}/" + (f"symbol={SYMBOL}/" if partition else "") + "data.parquet"
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        frame.to_parquet(path, index=False)
        manifest = {"dataset": dataset, "provider": "synthetic-test", "quality_grade": quality,
                    "columns": list(frame), "data_files": [{"path": rel}], "row_count": len(frame)}
        (root / "manifests").mkdir(exist_ok=True)
        (root / f"manifests/{dataset}.json").write_text(json.dumps(manifest))

    write("security_master", pd.DataFrame([dict(symbol=SYMBOL, asset_type="stock",
        listing_date=dates[0], start_date=dates[0], end_date=dates[-1],
        delisting_date=pd.NaT, active_at_source_end=True, canonical_symbol=SYMBOL,
        lifecycle_status="active", lifecycle_quality="B", lifecycle_source="synthetic")]))
    write("daily_market_state", pd.DataFrame(dict(symbol=SYMBOL, trade_date=dates,
        paused=False, is_st=False, high_limit=11., low_limit=9., no_price_limit=False,
        status_quality="B", st_quality="B", limit_quality="B",
        status_source="qlib-community-cn/derived", st_source="synthetic", limit_source="synthetic")),
        partition=True, quality="C")
    write("daily_valuation", pd.DataFrame(dict(symbol=SYMBOL, trade_date=dates,
        market_cap=np.arange(150) + 1_000_000., circulating_market_cap=np.arange(150) + 500_000.)),
        partition=True)
    write("industry_membership", pd.DataFrame([
        dict(symbol=SYMBOL, industry_code="110000", classification="sw_l1",
             start_date=dates[0], end_date=dates[124], quality_grade="B"),
        dict(symbol=SYMBOL, industry_code="480000", classification="sw_l1",
             start_date=dates[125], end_date=dates[-1], quality_grade="B")]), partition=True)
    write("corporate_actions", pd.DataFrame([
        dict(symbol=SYMBOL, action_date=dates[125], action_type="cash_dividend",
             cash_per_share=1., share_multiplier=np.nan),
        dict(symbol=SYMBOL, action_date=dates[125], action_type="bonus",
             cash_per_share=np.nan, share_multiplier=2.)]))
    return root, qlib, dates


def test_raw_units_and_lagged_filters_with_current_open_directions(tmp_path):
    root, qlib, dates = fixture(tmp_path)
    out = module().load_market_inputs(root, qlib_root=qlib, start=dates[120], end=dates[126])
    bars = out.bars.set_index("trade_date")
    row = bars.loc[dates[125]]
    assert row.open == 10. and row.close == 10.
    assert row.volume == 200_000. and row.money == 30_000_000.
    assert row.observation_date == dates[124]
    assert row.industry == "110000" and row.market_cap_lag == 1_000_124.
    assert row.in_historical_universe and row.screen_eligible
    assert bars.loc[dates[126], "industry"] == "480000"
    assert not bars.loc[dates[126], "screen_eligible"]
    assert row.lag_median_volume == 400_000.  # 仅已发生拆份换股数；现金分红不改股数。
    assert row.amount_med20_lag == 30_000_000.


def test_common_screen_excludes_cdr_model_but_keeps_ordinary_star_shares(tmp_path):
    root, qlib, dates = fixture(tmp_path)
    mod = module()
    prices = mod._raw_prices(qlib, SYMBOL, dates, dates[-1])
    state = pd.read_parquet(root / f"normalized/daily_market_state/symbol={SYMBOL}/data.parquet")
    value = pd.read_parquet(root / f"normalized/daily_valuation/symbol={SYMBOL}/data.parquet")
    industry = pd.read_parquet(root / f"normalized/industry_membership/symbol={SYMBOL}/data.parquet")
    membership = pd.DataFrame([dict(start_date=dates[0], end_date=dates[-1])])
    actions = pd.DataFrame(columns=["symbol", "ex_date", "share_multiplier"])
    rows = {}
    for symbol in ["SH688001", "SH689009"]:
        bars = mod._symbol_bars(symbol, SimpleNamespace(listing_date=dates[0]), prices, state,
            value, pd.DataFrame(), industry, membership, actions, dates, dates[124], dates[126])
        rows[symbol] = bars.set_index("trade_date")
    assert rows["SH688001"].loc[dates[124], "screen_eligible"]
    assert not rows["SH689009"].screen_eligible.any()
    assert not rows["SH688001"].loc[dates[126], "screen_eligible"]  # 原金融行业过滤保留。


def test_end_of_day_pause_inference_and_today_volume_never_set_open_capacity(tmp_path):
    root, qlib, dates = fixture(tmp_path)
    state_path = root / f"normalized/daily_market_state/symbol={SYMBOL}/data.parquet"
    state = pd.read_parquet(state_path)
    state.loc[state.trade_date.eq(dates[125]), "paused"] = True
    state.to_parquet(state_path, index=False)
    path = qlib / f"features/{SYMBOL.lower()}/volume.day.bin"
    values = np.fromfile(path, dtype="<f4")
    values[126] = 0.  # 当日完整成交量不能事前拒绝已有合法开盘报价。
    values.tofile(path)
    out = module().load_market_inputs(root, qlib_root=qlib, start=dates[125], end=dates[125])
    row = out.bars.set_index("trade_date").loc[dates[125]]
    assert row.reported_paused and pd.isna(row.paused_at_open)
    assert not row.buy_blocked and not row.sell_blocked
    assert row.not_executable_quote
    assert row.lag_median_volume == 400_000.
    assert out.audit["execution_contract"]["pause_inferred_from_full_day_is_not_preopen"]


def test_missing_open_state_blocks_and_membership_uses_prior_session(tmp_path):
    root, qlib, dates = fixture(tmp_path)
    for name in ("csi300", "csi500"):
        (qlib / f"instruments/{name}.txt").write_text(
            f"{SYMBOL}\t{dates[125].date()}\t{dates[-1].date()}\n")
    path = root / f"normalized/daily_market_state/symbol={SYMBOL}/data.parquet"
    state = pd.read_parquet(path)
    state.loc[state.trade_date.eq(dates[126]), "limit_quality"] = "C"
    state.to_parquet(path, index=False)
    bars = module().load_market_inputs(root, qlib_root=qlib, start=dates[125], end=dates[126]).bars.set_index("trade_date")
    assert not bars.loc[dates[125]].in_historical_universe
    assert bars.loc[dates[126]].in_historical_universe
    assert pd.isna(bars.loc[dates[126]].buy_blocked)


def test_current_st_blocks_new_buy_but_allows_sale_and_missing_open_is_unknown(tmp_path):
    root, qlib, dates = fixture(tmp_path)
    state_path = root / f"normalized/daily_market_state/symbol={SYMBOL}/data.parquet"
    state = pd.read_parquet(state_path)
    state.loc[state.trade_date.eq(dates[125]), "is_st"] = True
    state.to_parquet(state_path, index=False)
    path = qlib / f"features/{SYMBOL.lower()}/open.day.bin"
    values = np.fromfile(path, dtype="<f4")
    values[127] = np.nan
    values.tofile(path)
    bars = module().load_market_inputs(root, qlib_root=qlib, start=dates[125], end=dates[126]).bars.set_index("trade_date")
    assert bars.loc[dates[125]].buy_blocked and not bars.loc[dates[125]].sell_blocked
    assert pd.isna(bars.loc[dates[126]].buy_blocked) and pd.isna(bars.loc[dates[126]].sell_blocked)


def test_dividend_paydate_stays_unknown_until_documented_override(tmp_path):
    root, qlib, dates = fixture(tmp_path)
    loader = module().load_market_inputs
    out = loader(root, qlib_root=qlib, start=dates[120], end=dates[126])
    action = out.corporate_actions.iloc[0]
    assert action.cash_per_share == 1. and action.share_multiplier == 2.
    assert pd.isna(action.pay_date) and not action.cash_pay_date_known
    assert pd.isna(action.share_available_date) and not action.share_availability_known
    replacement = pd.DataFrame([dict(symbol=SYMBOL, ex_date=dates[125], pay_date=dates[127],
        cash_per_share=1., share_multiplier=2., share_available_date=dates[126],
        source_ref="official/dividend/synthetic")])
    out = loader(root, qlib_root=qlib, start=dates[120], end=dates[126], corporate_actions=replacement)
    action = out.corporate_actions.iloc[0]
    assert action.pay_date == dates[127] and action.cash_pay_date_known
    assert action.share_available_date == dates[126] and action.share_availability_known


def test_lifecycle_audit_only_blocks_actual_end_boundary_holdings():
    mod = module()
    dates = pd.bdate_range("2024-01-02", periods=5)
    events = pd.DataFrame([dict(symbol=SYMBOL, last_quote_date=dates[2],
        event_date=dates[4], canonical_symbol="SH600002", lifecycle_status="code_migrated",
        resolution_status="unresolved")])
    sold = pd.DataFrame([dict(symbol=SYMBOL, trade_date=dates[0], shares=100)])
    assert mod.audit_held_lifecycle_events(sold, events, dates).empty
    held = pd.DataFrame([dict(symbol=SYMBOL, trade_date=dates[2], shares=100)])
    result = mod.audit_held_lifecycle_events(held, events, dates)
    assert result.iloc[0].held_shares == 100
    assert result.iloc[0].blocks_confirmation
    assert result.iloc[0].canonical_symbol == "SH600002"


def test_lifecycle_delayed_registered_shares_after_last_quote_are_material():
    mod = module()
    dates = pd.to_datetime(["2024-01-02", "2024-01-03", "2024-01-04"])
    events = pd.DataFrame([dict(symbol=SYMBOL, last_quote_date=dates[1], event_date=dates[2],
                                resolution_status="unresolved")])
    holdings = pd.DataFrame([dict(symbol=SYMBOL, trade_date=dates[0], shares=500),
                             dict(symbol=SYMBOL, trade_date=dates[2], shares=250)])
    audit = mod.audit_held_lifecycle_events(holdings, events, dates)
    assert len(audit) == 1 and audit.iloc[0].holding_date == dates[2]
    assert audit.iloc[0].held_shares == 250 and audit.iloc[0].blocks_confirmation


def test_lifecycle_resolved_event_is_reported_without_blocking_later_holdings():
    mod = module()
    dates = pd.bdate_range("2024-01-02", periods=3)
    events = pd.DataFrame([dict(symbol=SYMBOL, last_quote_date=dates[1], event_date=dates[2],
                                resolution_status="resolved")])
    holdings = pd.DataFrame([dict(symbol=SYMBOL, trade_date=dates[2], shares=250)])
    audit = mod.audit_held_lifecycle_events(holdings, events, dates)
    assert len(audit) == 1 and not audit.iloc[0].blocks_confirmation


def share_exchange_contract():
    raw = pd.DataFrame([dict(symbol=SYMBOL, last_quote_date=pd.Timestamp("2024-01-03"),
        event_date=pd.Timestamp("2024-01-05"), resolution_status="unresolved",
        canonical_symbol=SYMBOL, lifecycle_status="delisted")])
    review = {"schema_version": 1, "events": [dict(kind="share-exchange", symbol=SYMBOL,
        new_symbol="SH600002", exchange_date="2024-01-05", share_available_date="2024-01-08",
        record_date="2024-01-04", ratio=1.2,
        source_ref="https://static.cninfo.com.cn/finalpage/2024-01-02/123.PDF",
        source_publication_date="2024-01-02", fractional_policy="floor-whole-shares-conservative",
        last_tradable_date="2024-01-03")]}
    dates = pd.bdate_range("2024-01-02", "2024-01-09")
    holdings = pd.DataFrame([dict(symbol=SYMBOL, trade_date="2024-01-03", shares=100),
        dict(symbol=SYMBOL, trade_date="2024-01-04", shares=100),
        dict(symbol="SH600002", trade_date="2024-01-04", shares=20),
        dict(symbol="SH600002", trade_date="2024-01-05", shares=140),
        dict(symbol="SH600002", trade_date="2024-01-08", shares=140)])
    return raw, review, dates, holdings


def executed_exchange(event, **changes):
    row = dict(symbol=event.symbol, new_symbol=event.new_symbol, conversion_id=event.conversion_id,
        exchange_date=event.exchange_date, share_available_date=event.share_available_date,
        executed_date="2024-01-05", ratio=event.ratio, source_ref=event.source_ref,
        fractional_policy=event.fractional_policy, status="executed", old_shares_before=100,
        old_shares_after=0, new_shares_before=20, new_shares_after=140, new_shares_issued=120,
        new_shares_bought_after_conversion=0, new_shares_sold_after_conversion=0,
        new_shares_end_of_day=140, uncredited_fractional_shares=0)
    row.update(changes)
    return pd.DataFrame([row])


def test_share_exchange_review_keeps_raw_boundary_and_only_documents_supported_event():
    raw, review, _, _ = share_exchange_contract()
    result = module().apply_lifecycle_review(raw, review)
    event = result["lifecycle_events"].iloc[0]
    assert len(result["lifecycle_events"]) == len(raw)
    assert raw.iloc[0].resolution_status == "unresolved"
    assert event.kind == "share-exchange" and event.resolution_status == "documented-share-exchange"
    assert event.last_quote_date == pd.Timestamp("2024-01-03")
    assert event.last_tradable_date == pd.Timestamp("2024-01-03")
    assert event.new_symbol == "SH600002" and event.ratio == 1.2
    assert result["documented_share_exchange_count"] == 1


def test_share_exchange_review_propagates_only_the_explicit_prelisting_policy():
    raw, review, _, _ = share_exchange_contract()
    policy = "carry-old-last-value-through-final-ratio"
    review["events"][0]["pre_listing_valuation_policy"] = policy
    result = module().apply_lifecycle_review(raw, review)
    assert result["lifecycle_events"].iloc[0].pre_listing_valuation_policy == policy
    assert result["lifecycle_events"].iloc[0].exchange_date == pd.Timestamp("2024-01-05")
    review["events"][0]["pre_listing_valuation_policy"] = "future-listing-price"
    with pytest.raises(ValueError, match="lifecycle-review"):
        module().apply_lifecycle_review(raw, review)


@pytest.mark.parametrize("changes", [dict(source_ref="https://example.com/a.PDF"),
    dict(source_publication_date="2024-01-05"), dict(ratio=0), dict(new_symbol=SYMBOL),
    dict(share_available_date="2024-01-04"), dict(fractional_policy="guess-nearest"),
    dict(symbol="SH600003")])
def test_share_exchange_review_rejects_invalid_source_dates_symbols_or_ratio(changes):
    raw, review, _, _ = share_exchange_contract()
    review["events"][0].update(changes)
    with pytest.raises(ValueError, match="lifecycle-review"):
        module().apply_lifecycle_review(raw, review)


def test_documented_share_exchange_without_execution_ledger_remains_blocked():
    raw, review, dates, holdings = share_exchange_contract()
    mod = module()
    events = mod.apply_lifecycle_review(raw, review)["lifecycle_events"]
    audit = mod.audit_held_lifecycle_events(holdings, events, dates)
    assert len(audit) == 1 and audit.iloc[0].blocks_confirmation
    assert "missing-execution-ledger" in audit.iloc[0].execution_errors
    events["resolution_status"] = "resolved"
    assert mod.audit_held_lifecycle_events(holdings, events, dates).iloc[0].blocks_confirmation


def test_share_exchange_execution_verifies_old_clearance_new_receipt_and_source():
    raw, review, dates, holdings = share_exchange_contract()
    mod = module()
    events = mod.apply_lifecycle_review(raw, review)["lifecycle_events"]
    audit = mod.audit_held_lifecycle_events(holdings, events, dates, executed_exchange(events.iloc[0]))
    assert len(audit) == 1 and not audit.iloc[0].blocks_confirmation
    assert audit.iloc[0].execution_audit_status == "verified-share-exchange"


@pytest.mark.parametrize("changes", [dict(old_shares_after=1), dict(old_shares_before=101),
    dict(new_shares_issued=119), dict(new_shares_after=139), dict(status="planned"),
    dict(ratio=1.3), dict(source_ref="https://example.com/a.pdf")])
def test_share_exchange_invalid_execution_ledger_does_not_resolve_event(changes):
    raw, review, dates, holdings = share_exchange_contract()
    mod = module()
    events = mod.apply_lifecycle_review(raw, review)["lifecycle_events"]
    audit = mod.audit_held_lifecycle_events(holdings, events, dates,
        executed_exchange(events.iloc[0], **changes))
    assert audit.iloc[0].blocks_confirmation


def test_share_exchange_missing_new_receipt_or_later_old_residue_blocks():
    raw, review, dates, holdings = share_exchange_contract()
    mod = module()
    events = mod.apply_lifecycle_review(raw, review)["lifecycle_events"]
    ledger = executed_exchange(events.iloc[0])
    missing_new = holdings[~(holdings.symbol.eq("SH600002") & holdings.trade_date.eq("2024-01-05"))]
    assert mod.audit_held_lifecycle_events(missing_new, events, dates, ledger).iloc[0].blocks_confirmation
    residual = pd.concat([holdings, pd.DataFrame([dict(symbol=SYMBOL, trade_date="2024-01-08", shares=1)])])
    assert mod.audit_held_lifecycle_events(residual, events, dates, ledger).iloc[0].blocks_confirmation


def test_share_exchange_new_shares_sold_on_execution_day_are_accounted_for():
    raw, review, dates, holdings = share_exchange_contract()
    review["events"][0]["share_available_date"] = "2024-01-05"
    mod = module()
    events = mod.apply_lifecycle_review(raw, review)["lifecycle_events"]
    holdings.loc[holdings.symbol.eq("SH600002") & holdings.trade_date.eq("2024-01-05"), "shares"] = 40
    ledger = executed_exchange(events.iloc[0], new_shares_sold_after_conversion=100,
                               new_shares_end_of_day=40)
    assert not mod.audit_held_lifecycle_events(holdings, events, dates, ledger).iloc[0].blocks_confirmation


def test_two_old_securities_receiving_same_new_stock_have_conserved_group_credits():
    raw, review, dates, holdings = share_exchange_contract()
    raw = pd.concat([raw, raw.assign(symbol="SH600003", canonical_symbol="SH600003")], ignore_index=True)
    review["events"].append(dict(review["events"][0], symbol="SH600003"))
    holdings = pd.concat([holdings, pd.DataFrame([dict(symbol="SH600003", trade_date="2024-01-04", shares=50)])])
    holdings.loc[holdings.symbol.eq("SH600002") & holdings.trade_date.eq("2024-01-05"), "shares"] = 200
    mod = module()
    events = mod.apply_lifecycle_review(raw, review)["lifecycle_events"]
    first = executed_exchange(events[events.symbol.eq(SYMBOL)].iloc[0], new_shares_end_of_day=200)
    second = executed_exchange(events[events.symbol.eq("SH600003")].iloc[0], old_shares_before=50,
        new_shares_before=140, new_shares_after=200, new_shares_issued=60, new_shares_end_of_day=200)
    audit = mod.audit_held_lifecycle_events(holdings, events, dates, pd.concat([first, second]))
    assert len(audit) == 2 and not audit.blocks_confirmation.any()


def test_share_exchange_floor_fraction_is_reported_and_verified():
    raw, review, dates, holdings = share_exchange_contract()
    review["events"][0]["ratio"] = 1.203
    mod = module()
    events = mod.apply_lifecycle_review(raw, review)["lifecycle_events"]
    ledger = executed_exchange(events.iloc[0], uncredited_fractional_shares=.3)
    assert not mod.audit_held_lifecycle_events(holdings, events, dates, ledger).iloc[0].blocks_confirmation
    ledger["uncredited_fractional_shares"] = .2
    assert mod.audit_held_lifecycle_events(holdings, events, dates, ledger).iloc[0].blocks_confirmation


def test_share_exchange_source_decimal_ratio_is_preserved_for_whole_share_floor():
    raw, review, dates, holdings = share_exchange_contract()
    review["events"][0]["ratio"] = "1.15"
    mod = module()
    events = mod.apply_lifecycle_review(raw, review)["lifecycle_events"]
    assert events.iloc[0].ratio == events.iloc[0].ratio_decimal == "1.15"
    holdings.loc[holdings.symbol.eq("SH600002") & holdings.trade_date.eq("2024-01-05"), "shares"] = 135
    ledger = executed_exchange(events.iloc[0], new_shares_issued=115, new_shares_after=135,
        new_shares_end_of_day=135, uncredited_fractional_shares_decimal="0")
    assert not mod.audit_held_lifecycle_events(holdings, events, dates, ledger).iloc[0].blocks_confirmation


def test_share_exchange_finite_ratio_and_documentation_are_required_even_with_ledger():
    raw, review, dates, holdings = share_exchange_contract()
    mod = module()
    events = mod.apply_lifecycle_review(raw, review)["lifecycle_events"]
    ledger = executed_exchange(events.iloc[0], ratio=np.nan)
    assert mod.audit_held_lifecycle_events(holdings, events, dates, ledger).iloc[0].blocks_confirmation


def test_documented_conversion_before_cached_boundary_is_still_audited():
    raw, review, dates, holdings = share_exchange_contract()
    raw["last_quote_date"] = pd.Timestamp("2024-01-08")
    mod = module()
    events = mod.apply_lifecycle_review(raw, review)["lifecycle_events"]
    ledger = executed_exchange(events.iloc[0])
    audit = mod.audit_held_lifecycle_events(holdings, events, dates, ledger)
    assert len(audit) == 1 and not audit.iloc[0].blocks_confirmation


def test_execution_ledger_cannot_claim_positive_conversion_without_old_holdings():
    raw, review, dates, holdings = share_exchange_contract()
    mod = module()
    events = mod.apply_lifecycle_review(raw, review)["lifecycle_events"]
    ledger = executed_exchange(events.iloc[0])
    no_old = holdings[~holdings.symbol.eq(SYMBOL)]
    audit = mod.audit_held_lifecycle_events(no_old, events, dates, ledger)
    assert len(audit) == 1 and audit.iloc[0].blocks_confirmation
    assert "old-shares-before-snapshot-mismatch" in audit.iloc[0].execution_errors


def test_no_held_old_shares_and_no_execution_does_not_block_unaffected_portfolio():
    raw, review, dates, holdings = share_exchange_contract()
    mod = module()
    events = mod.apply_lifecycle_review(raw, review)["lifecycle_events"]
    assert mod.audit_held_lifecycle_events(holdings[~holdings.symbol.eq(SYMBOL)], events, dates).empty


def test_optional_documented_pause_is_separate_from_cached_boundary():
    raw, review, _, _ = share_exchange_contract()
    review["events"][0].update(last_tradable_date="2024-01-02", old_suspension_start="2024-01-03",
        old_suspension_source_ref=review["events"][0]["source_ref"],
        old_suspension_source_publication_date="2024-01-02")
    result = module().apply_lifecycle_review(raw, review)
    assert result["lifecycle_events"].iloc[0].last_quote_date == pd.Timestamp("2024-01-03")
    assert result["lifecycle_events"].iloc[0].last_tradable_date == pd.Timestamp("2024-01-02")
    assert result["pause_override_events"][0]["start_date"] == "2024-01-03"


def test_documented_pause_uses_its_own_public_source_alias():
    raw, review, _, _ = share_exchange_contract()
    review["events"][0].update(last_tradable_date="2024-01-02", old_suspension_start="2024-01-03",
        suspension_source_ref="https://static.cninfo.com.cn/finalpage/2024-01-01/456.PDF",
        suspension_source_publication_date="2024-01-01")
    result = module().apply_lifecycle_review(raw, review)
    assert result["pause_override_events"][0]["source_ref"].endswith("456.PDF")
    assert result["pause_override_events"][0]["source_publication_date"] == "2024-01-01"


def test_market_loader_documents_share_exchange_and_pause_without_changing_raw_prices(tmp_path):
    root, qlib, dates = fixture(tmp_path)
    path = root / "normalized/security_master/data.parquet"
    master = pd.read_parquet(path)
    master.loc[:, "end_date"] = dates[125]
    master.loc[:, "delisting_date"] = dates[128]
    master.loc[:, "active_at_source_end"] = False
    master.to_parquet(path, index=False)
    pub = str(dates[127].date())
    review = {"events": [dict(kind="share-exchange", symbol=SYMBOL, new_symbol="SH600002", ratio=1.2,
        exchange_date=str(dates[128].date()), share_available_date=str(dates[129].date()),
        record_date=str(dates[127].date()), source_publication_date=pub,
        source_ref=f"https://static.cninfo.com.cn/finalpage/{pub}/123.PDF",
        fractional_policy="floor-whole-shares-conservative", last_tradable_date=str(dates[124].date()),
        old_suspension_start=str(dates[125].date()))]}
    out = module().load_market_inputs(root, qlib_root=qlib, start=dates[120], end=dates[135],
                                      lifecycle_review=review)
    event = out.lifecycle_events.iloc[0]
    assert event.last_quote_date == dates[125] and event.last_tradable_date == dates[124]
    assert event.resolution_status == "documented-share-exchange"
    row = out.bars[out.bars.trade_date.eq(dates[125])].iloc[0]
    assert row.open == row.close == 10. and row.volume == 200_000.
    assert row.paused and row.paused_at_open and row.buy_blocked and row.sell_blocked
    assert row.screen_eligible  # 仅恢复物理成交屏障，不改变投资筛选。


def test_symbol_date_queries_project_columns_and_push_down_filters(tmp_path, monkeypatch):
    root, qlib, dates = fixture(tmp_path)
    original = pd.read_parquet
    calls = []
    def checked(path, *args, **kwargs):
        calls.append((str(path), kwargs))
        return original(path, *args, **kwargs)
    monkeypatch.setattr(pd, "read_parquet", checked)
    module().load_market_inputs(root, qlib_root=qlib, symbols=[SYMBOL], start=dates[125], end=dates[125])
    partition_reads = [(path, options) for path, options in calls if "symbol=" in path]
    assert partition_reads
    assert all(options.get("columns") for _, options in partition_reads)
    assert all(options.get("filters") for _, options in partition_reads)


def test_default_warmup_is_available_to_account_without_extending_evaluation(tmp_path):
    root, qlib, dates = fixture(tmp_path)
    out = module().load_market_inputs(root, qlib_root=qlib, start=dates[125], end=dates[126])
    assert out.calendar.equals(dates[125:127])
    assert out.bars.trade_date.min() == dates[62]
    assert out.audit["warmup_sessions"] == 63
    assert out.audit["evaluation_bar_rows"] == 2


def test_zero_realized_volume_is_post_run_failure_only_for_actual_fills(tmp_path):
    root, qlib, dates = fixture(tmp_path)
    mod = module()
    out = mod.load_market_inputs(root, qlib_root=qlib, start=dates[125], end=dates[126])
    bars = out.bars.copy()
    bars.loc[bars.trade_date.eq(dates[125]), "volume"] = 0.
    trades = pd.DataFrame([dict(symbol=SYMBOL, trade_date=dates[125], filled_shares=100),
                           dict(symbol=SYMBOL, trade_date=dates[126], filled_shares=100)])
    invalid = mod.audit_executed_quote_validity(trades, bars)
    assert len(invalid) == 1 and invalid.iloc[0].trade_date == dates[125]
    assert invalid.iloc[0].blocks_confirmation


@pytest.mark.parametrize("fills,volume", [([500], 1), ([100, 100], 150)])
def test_realized_volume_postaudit_checks_individual_and_combined_fills(fills, volume):
    mod = module()
    date = pd.Timestamp("2024-01-03")
    trades = pd.DataFrame([dict(symbol=SYMBOL, trade_date=date, filled_shares=shares) for shares in fills])
    bars = pd.DataFrame([dict(symbol=SYMBOL, trade_date=date, open=10., volume=float(volume))])
    invalid = mod.audit_executed_quote_validity(trades, bars)
    assert len(invalid) == len(fills) and invalid.blocks_confirmation.all()
    assert invalid.filled_shares_daily_total.eq(sum(fills)).all()


def test_realized_volume_limit_accepts_total_equal_to_actual_full_day_volume():
    mod = module()
    date = pd.Timestamp("2024-01-03")
    trades = pd.DataFrame([dict(symbol=SYMBOL, trade_date=date, filled_shares=100)] * 2)
    bars = pd.DataFrame([dict(symbol=SYMBOL, trade_date=date, open=10., volume=200.)])
    assert mod.audit_executed_quote_validity(trades, bars).empty


def normalized_dividend_report(**changes):
    record = dict(symbol="600001.SH", ex_date="2024-05-20", record_date="2024-05-17",
        cash_dividend_per_pre_action_share="0.6", share_multiplier="1.3",
        cash_available_date="2024-05-21", share_available_date="2024-05-22",
        stock_bonus_rate="0.1", capital_conversion_rate="0.2", row_index=0,
        source_ref="tushare-compatible/dividend/synthetic", audit_flags=[],
        exclusion_reasons=[], raw={"div_proc": "实施"}, **{})
    record.update(changes)
    actions = [] if record["exclusion_reasons"] else [{k: v for k, v in record.items()
               if k not in {"raw", "exclusion_reasons"}}]
    return {"records": [record], "actions": actions, "complete_history_proven": False}


def local_action(**changes):
    result = dict(symbol=SYMBOL, ex_date="2024-05-20", pay_date=pd.NaT,
        cash_per_share=.6, share_multiplier=1.3, share_available_date=pd.NaT,
        source_ref="eastmoney/sharebonus", quality_grade="B")
    result.update(changes)
    return result


def independent_action(**changes):
    row = dict(symbol="600001.SH", ex_date="2024-05-20", record_date="2024-05-17",
        pay_date=None, share_available_date="2024-05-22", cash_per_share=.6, share_multiplier=1.3,
        stock_bonus_rate=.1, capital_conversion_rate=.2, progress="实施",
        source_ref="https://money.finance.sina.com.cn/corp/go.php/example#sharebonus_1")
    row.update(changes)
    return row


def cash_display_evidence(**changes):
    return {"cash_per_share": .251407, "share_multiplier": 1., "raw_cash_per_10": "2.51407",
        "source_unit": "gross CNY per 10 pre-action shares",
        "source_ref": independent_action()["source_ref"], **changes}


@pytest.mark.parametrize("local_cash,vendor_cash", [(.2514069, .2514069), (.2514068, .2514069),
                                                  (.2514071, .2514069)])
def test_three_source_display_rounding_keeps_local_cash_and_nonblocking_precision_audit(local_cash, vendor_cash):
    evidence = cash_display_evidence()
    report = normalized_dividend_report(cash_dividend_per_pre_action_share=str(vendor_cash),
        share_multiplier="1", stock_bonus_rate="0", capital_conversion_rate="0",
        share_available_date=None, independent_cash_evidence=evidence)
    result = module().reconcile_corporate_actions(pd.DataFrame([local_action(cash_per_share=local_cash,
        share_multiplier=1.)]), report, independent_actions=[independent_action(cash_per_share=.251407,
            share_multiplier=1., stock_bonus_rate=0., capital_conversion_rate=0., share_available_date=None)])
    row = result["actions"].iloc[0]
    assert row.cash_per_share == local_cash
    assert row.source_ref == row.cash_amount_source_ref == "eastmoney/sharebonus"
    assert row.independent_cash_per_share == .251407 and row.vendor_cash_per_share == vendor_cash
    assert not row.action_requires_manual_review and row.action_audit_status == "rounded-compatible"
    assert "cash-rounded-compatible" in row.cash_precision_flags
    assert any(a["comparison"] == "rounded-compatible" for a in row.cash_precision_audit)
    assert row.pay_date == pd.Timestamp("2024-05-21") and not result["unresolved_candidates"]


@pytest.mark.parametrize("evidence", [cash_display_evidence(raw_cash_per_10=None),
    cash_display_evidence(source_unit="CNY per share"), cash_display_evidence(share_multiplier=1.3)])
def test_market_display_rule_cannot_clear_conflict_without_precision_or_matching_multiplier(evidence):
    report = normalized_dividend_report(cash_dividend_per_pre_action_share="0.2514069",
        share_multiplier="1", stock_bonus_rate="0", capital_conversion_rate="0",
        share_available_date=None, independent_cash_evidence=evidence)
    row = module().reconcile_corporate_actions(pd.DataFrame([local_action(cash_per_share=.2514069,
        share_multiplier=1.)]), report, independent_actions=[independent_action(cash_per_share=.251407,
            share_multiplier=1., stock_bonus_rate=0., capital_conversion_rate=0., share_available_date=None)])["actions"].iloc[0]
    assert row.action_requires_manual_review and pd.isna(row.pay_date)


def test_vendor_only_rounding_compatibility_retains_original_finer_vendor_amount():
    report = normalized_dividend_report(cash_dividend_per_pre_action_share="0.2514069",
        share_multiplier="1", stock_bonus_rate="0", capital_conversion_rate="0",
        share_available_date=None, independent_cash_evidence=cash_display_evidence(),
        cash_amount_source_ref="tushare-compatible/dividend/synthetic")
    row = module().reconcile_corporate_actions(pd.DataFrame(), report,
        independent_actions=[independent_action(cash_per_share=.251407, share_multiplier=1.,
            stock_bonus_rate=0., capital_conversion_rate=0., share_available_date=None)])["actions"].iloc[0]
    assert row.cash_per_share == .2514069
    assert row.cash_amount_source_ref == "tushare-compatible/dividend/synthetic"
    assert not row.action_requires_manual_review


def test_precision_index_keeps_undated_proposals_without_assuming_an_ex_date():
    report = normalized_dividend_report(cash_dividend_per_pre_action_share="0.2514069",
        share_multiplier="1", stock_bonus_rate="0", capital_conversion_rate="0",
        share_available_date=None, independent_cash_evidence=cash_display_evidence())
    report["records"].append(dict(symbol="600001.SH", ex_date=None, raw={"div_proc": "预案"},
                                   independent_cash_evidence=None))
    row = module().reconcile_corporate_actions(pd.DataFrame([local_action(cash_per_share=.2514069,
        share_multiplier=1.)]), report, independent_actions=[independent_action(cash_per_share=.251407,
            share_multiplier=1., stock_bonus_rate=0., capital_conversion_rate=0., share_available_date=None)])["actions"].iloc[0]
    assert not row.action_requires_manual_review and len(report["records"]) == 2


def test_cached_cash_only_conflict_can_be_revalidated_by_same_source_precision():
    evidence = cash_display_evidence()
    local = local_action(cash_per_share=.2514069, share_multiplier=1.,
        independent_action_conflicted=True, independent_action_audit_flags=("local-vendor-cash-conflict",),
        independent_cash_per_share=.251407, independent_share_multiplier=1.,
        independent_action_source_ref=evidence["source_ref"])
    report = normalized_dividend_report(cash_dividend_per_pre_action_share="0.2514069",
        share_multiplier="1", stock_bonus_rate="0", capital_conversion_rate="0",
        share_available_date=None, independent_cash_evidence=evidence)
    row = module().reconcile_corporate_actions(pd.DataFrame([local]), report,
        independent_actions=[independent_action(cash_per_share=.251407, share_multiplier=1.,
            stock_bonus_rate=0., capital_conversion_rate=0., share_available_date=None)])["actions"].iloc[0]
    assert not row.action_requires_manual_review and row.cash_per_share == .2514069
    assert any(a.get("stage") == "cached-independent-cash-conflict-revalidation" for a in row.cash_precision_audit)


def test_new_rounded_display_cannot_erase_previously_material_source_conflict():
    local = local_action(cash_per_share=.6, share_multiplier=1., independent_action_conflicted=True,
        independent_action_audit_flags=("local-vendor-cash-conflict",), independent_cash_per_share=.7,
        independent_share_multiplier=1., independent_action_source_ref=independent_action()["source_ref"])
    evidence = cash_display_evidence(cash_per_share=.6, raw_cash_per_10="6.0")
    report = normalized_dividend_report(cash_dividend_per_pre_action_share="0.6", share_multiplier="1",
        stock_bonus_rate="0", capital_conversion_rate="0", share_available_date=None,
        independent_cash_evidence=evidence)
    row = module().reconcile_corporate_actions(pd.DataFrame([local]), report,
        independent_actions=[independent_action(cash_per_share=.6, share_multiplier=1.,
            stock_bonus_rate=0., capital_conversion_rate=0., share_available_date=None)])["actions"].iloc[0]
    assert row.action_requires_manual_review


def original_action_review(**changes):
    event = dict(symbol="SH603883", ex_date="2024-06-27", record_date="2024-06-26",
        pay_date="2024-06-27", share_available_date="2024-06-27", cash_per_share=.66,
        share_multiplier=1.3, stock_bonus_rate=0., capital_conversion_rate=.3,
        source_ref="https://static.cninfo.com.cn/finalpage/2024-06-21/1220415873.PDF",
        source_publication_date="2024-06-21", status="documented",
        basis="gross-CNY-per-pre-action-share", pages=[1, 2])
    event.update(changes)
    return {"schema_version": 1, "events": [event]}


def original_action_conflict():
    row = local_action(symbol="SH603883", ex_date="2024-06-27", cash_per_share=.66,
        action_requires_manual_review=True, action_audit_status="conflict",
        action_audit_flags=("independent-action-conflict",), independent_action_conflicted=True,
        vendor_cash_per_share=.5, independent_cash_per_share=.5)
    comparison = dict(symbol="SH603883", ex_date="2024-06-27", local_cash_per_share=.66,
        vendor_cash_per_share=.5, independent_cash_per_share=.5, reasons=["independent-action-conflict"])
    return {"actions": pd.DataFrame([row]), "comparisons": [comparison],
            "unresolved_candidates": [dict(comparison)], "counts": {"conflict": 1}}


@pytest.mark.parametrize("source", ["", "http://static.cninfo.com.cn/a.PDF",
                                    "https://example.com/a.PDF", "/tmp/a.pdf"])
def test_original_action_resolution_rejects_invalid_or_nonofficial_source_without_mutation(source):
    mod = module()
    reconciliation = original_action_conflict()
    with pytest.raises(ValueError, match="original-action"):
        mod.apply_original_action_evidence(reconciliation, original_action_review(source_ref=source))
    assert reconciliation["actions"].iloc[0].action_requires_manual_review
    assert len(reconciliation["unresolved_candidates"]) == 1


def test_original_action_resolution_only_clears_exact_symbol_and_ex_date():
    mod = module()
    reconciliation = original_action_conflict()
    others = [dict(symbol="SH603883", ex_date="2024-06-28", reasons=["other-day"]),
              dict(symbol="SH603883", ex_date=None, reasons=["undated"]),
              dict(symbol=SYMBOL, ex_date="2024-06-27", reasons=["other-symbol"])]
    reconciliation["unresolved_candidates"].extend(others)
    result = mod.apply_original_action_evidence(reconciliation, original_action_review())
    assert result["unresolved_candidates"] == others
    assert len(reconciliation["unresolved_candidates"]) == 4
    assert result["comparisons"] == reconciliation["comparisons"]
    assert result["counts"] == {"conflict": 1}


def test_original_special_dividend_resolves_account_terms_and_retains_three_sources():
    mod = module()
    reconciliation = original_action_conflict()
    result = mod.apply_original_action_evidence(reconciliation, original_action_review())
    row = result["actions"].iloc[0]
    assert row.cash_per_share == .66 and row.share_multiplier == 1.3
    assert row.stock_bonus_rate == 0 and row.capital_conversion_rate == .3
    assert row.record_date == pd.Timestamp("2024-06-26")
    assert row.pay_date == row.share_available_date == pd.Timestamp("2024-06-27")
    assert not row.action_requires_manual_review and not row.independent_action_conflicted
    assert row.action_audit_status == "original-document-resolved"
    assert row.vendor_cash_per_share == row.independent_cash_per_share == .5
    assert row.original_action_source_ref.endswith("1220415873.PDF")
    assert result["original_resolution"][0]["prior_terms"]["action_requires_manual_review"]
    assert result["original_resolution"][0]["prior_terms"]["local_cash_per_share"] == .66
    assert result["original_resolution"][0]["evidence"]["pages"] == [1, 2]
    assert not result["requires_cached_share_unit_refresh"]
    again = mod.apply_original_action_evidence(result, original_action_review())
    assert len(again["original_resolution"]) == 1


def test_original_action_resolution_supports_cached_audit_plus_actions_without_reload():
    mod = module()
    reconciliation = original_action_conflict()
    frame = reconciliation.pop("actions")
    result = mod.apply_original_action_evidence(reconciliation, original_action_review(), actions=frame)
    assert result["actions"].iloc[0].cash_per_share == .66
    assert result["actions"].iloc[0].record_date == pd.Timestamp("2024-06-26")
    assert "actions" not in reconciliation


def test_original_share_ratio_change_requires_cached_share_unit_refresh_until_rebuilt():
    mod = module()
    review = original_action_review(share_multiplier=1.4, capital_conversion_rate=.4)
    result = mod.apply_original_action_evidence(original_action_conflict(), review)
    assert result["requires_cached_share_unit_refresh"]
    assert mod.apply_original_action_evidence(result, review)["requires_cached_share_unit_refresh"]


@pytest.mark.parametrize("changes", [
    {"source_publication_date": "2024-06-27"}, {"source_publication_date": "2024-06-20"},
    {"record_date": "2024-06-27"},
    {"pay_date": None}, {"share_available_date": None}, {"cash_per_share": -.1},
    {"capital_conversion_rate": .4}, {"status": "unverified"}, {"basis": "after-tax"},
])
def test_original_resolution_requires_dated_complete_consistent_gross_terms(changes):
    with pytest.raises(ValueError, match="original-action"):
        module().apply_original_action_evidence(original_action_conflict(), original_action_review(**changes))


def test_original_resolution_can_leave_positive_bonus_tax_basis_unknown_for_account_gate():
    result = module().apply_original_action_evidence(original_action_conflict(),
        original_action_review(stock_bonus_rate=.1, capital_conversion_rate=.2))
    row = result["actions"].iloc[0]
    assert row.stock_bonus_rate == .1 and pd.isna(row.bonus_tax_par_value_per_share)
    assert not row.action_requires_manual_review


def undated_record_fixture(record_date="1994-04-13", **changes):
    raw = dict(ts_code="600699.SH", end_date="19931231", ann_date=None,
        div_proc="实施", stk_div=0, stk_bo_rate=None, stk_co_rate=None,
        cash_div=None, cash_div_tax=.12, record_date=None, ex_date=None,
        pay_date=None, div_listdate=None, imp_ann_date="19940401")
    evidence = dict(symbol="SH600699", status="documented", record_date=record_date,
        raw_signature=raw, source_refs=[
            "https://vip.stock.finance.sina.com.cn/corp/go.php/vISSUE_ShareBonus/stockid/600699.phtml",
            "https://webf10.dzh.com.cn/SH/B11/SH600699_B11.html"],
        source_title="两独立历史表的已核登记日", quality_grade="B-independent-tables")
    evidence.update(changes)
    candidate = dict(symbol="SH600699", ex_date=None, record_date=None,
        reasons=["vendor-invalid-ex-date"], vendor_versions=[dict(raw=raw.copy(),
            cash_dividend_per_pre_action_share=.12, source_ref="tushare-compatible")])
    reconciliation = dict(actions=pd.DataFrame(), comparisons=[], unresolved_candidates=[candidate])
    return reconciliation, dict(events=[], undated_record_dates=[evidence])


def test_undated_record_evidence_only_restores_exact_candidate_scope_without_guessing_ex():
    mod = module()
    reconciliation, review = undated_record_fixture()
    result = mod.apply_original_action_evidence(reconciliation, review)
    candidate = result["unresolved_candidates"][0]
    assert candidate["record_date"] == "1994-04-13" and candidate["ex_date"] is None
    assert candidate["vendor_versions"] == reconciliation["unresolved_candidates"][0]["vendor_versions"]
    assert candidate["reasons"] == ["vendor-invalid-ex-date"] and result["actions"].empty
    assert reconciliation["unresolved_candidates"][0]["record_date"] is None
    assert result["undated_record_date_resolution_count"] == 1
    audit = result["undated_record_date_resolution"][0]
    assert audit["evidence"]["quality_grade"] == "B-independent-tables"
    assert audit["resolution"] == "documented-record-date-only-no-ex-date-or-action-resolution"
    dates = pd.bdate_range("2018-01-02", periods=3)
    held = pd.DataFrame([dict(symbol="SH600699", trade_date=dates[0], shares=100)])
    assert len(mod.audit_held_action_conflicts(held, reconciliation["unresolved_candidates"], dates)) == 1
    assert mod.audit_held_action_conflicts(held, result["unresolved_candidates"], dates).empty
    again = mod.apply_original_action_evidence(result, review)
    assert again["undated_record_date_resolution_count"] == 1


def test_undated_record_evidence_in_research_period_still_blocks_actual_entitlement():
    mod = module()
    reconciliation, review = undated_record_fixture(record_date="2018-01-02")
    result = mod.apply_original_action_evidence(reconciliation, review)
    dates = pd.bdate_range("2018-01-02", periods=3)
    held = pd.DataFrame([dict(symbol="SH600699", trade_date=dates[0], shares=100)])
    assert len(mod.audit_held_action_conflicts(held, result["unresolved_candidates"], dates)) == 1


@pytest.mark.parametrize("change", ["value", "missing-field", "extra-field", "mixed-version", "missing-version"])
def test_undated_record_evidence_requires_every_complete_raw_version_to_match(change):
    reconciliation, review = undated_record_fixture()
    versions = reconciliation["unresolved_candidates"][0]["vendor_versions"]
    if change == "value":
        versions[0]["raw"]["cash_div_tax"] = .13
    elif change == "missing-field":
        versions[0]["raw"].pop("ann_date")
    elif change == "extra-field":
        versions[0]["raw"]["unknown"] = None
    elif change == "mixed-version":
        versions.append(dict(raw=dict(versions[0]["raw"], imp_ann_date="19940402")))
    else:
        versions.clear()
    result = module().apply_original_action_evidence(reconciliation, review)
    assert result["unresolved_candidates"] == reconciliation["unresolved_candidates"]
    assert result["undated_record_date_resolution_count"] == 0


def test_undated_record_evidence_preserves_dated_events_known_records_and_other_symbols():
    reconciliation, review = undated_record_fixture()
    first = reconciliation["unresolved_candidates"][0]
    reconciliation["unresolved_candidates"] = [
        dict(first, ex_date="1994-04-14"), dict(first, record_date="1994-04-13"),
        dict(first, symbol="SH600001")]
    result = module().apply_original_action_evidence(reconciliation, review)
    assert result["unresolved_candidates"] == reconciliation["unresolved_candidates"]
    assert result["undated_record_date_resolution_count"] == 0


@pytest.mark.parametrize("changes", [
    {"source_refs": ["https://sina.com.cn/one"]},
    {"source_refs": ["https://sina.com.cn/one", "https://vip.sina.com.cn/two"]},
    {"source_refs": ["http://sina.com.cn/one", "https://dzh.com.cn/two"]},
    {"source_title": ""}, {"status": "unverified"}, {"record_date": "bad-date"},
    {"symbol": "SH600001"}, {"quality_grade": "A-original-document"},
])
def test_undated_record_evidence_rejects_unverified_or_incomplete_sources(changes):
    reconciliation, review = undated_record_fixture(**changes)
    with pytest.raises(ValueError, match="undated-record"):
        module().apply_original_action_evidence(reconciliation, review)
    assert reconciliation["unresolved_candidates"][0]["record_date"] is None


def original_undated_record_fixture(**changes):
    reconciliation, review = undated_record_fixture(record_date="2008-12-26",
        quality_grade="A-original-document", source_publication_date="2013-02-05",
        source_refs=["https://static.cninfo.com.cn/finalpage/2013-02-05/62109660.PDF"],
        source_pages=[3, 6, 8], document_page_count=9, **changes)
    evidence = review["undated_record_dates"][0]
    candidate = reconciliation["unresolved_candidates"][0]
    evidence["symbol"] = candidate["symbol"] = "SH600556"
    for raw in (evidence["raw_signature"], candidate["vendor_versions"][0]["raw"]):
        raw.update(ts_code="600556.SH", end_date="20081218", ann_date="20090223",
            stk_div=.3, stk_co_rate=.3, cash_div_tax=None, div_listdate="20130208", imp_ann_date="20091027")
    return reconciliation, review


def undated_ex_fixture(ex_date="1992-03-09", **changes):
    reconciliation, review = undated_record_fixture()
    evidence = review.pop("undated_record_dates")[0]
    evidence.pop("record_date")
    evidence.update(ex_date=ex_date, source_title="独立历史表已核除息日", **changes)
    candidate = reconciliation["unresolved_candidates"][0]
    evidence["symbol"] = candidate["symbol"] = "SH600602"
    candidate["vendor_versions"][0]["cash_dividend_per_pre_action_share"] = 10
    for raw in (evidence["raw_signature"], candidate["vendor_versions"][0]["raw"]):
        raw.update(ts_code="600602.SH", end_date="19911231", ann_date="19920301",
                   cash_div_tax=10, imp_ann_date="19920329")
    review["undated_ex_dates"] = [evidence]
    return reconciliation, review


def test_original_undated_record_accepts_later_official_document_without_promoting_action():
    mod = module()
    reconciliation, review = original_undated_record_fixture()
    result = mod.apply_original_action_evidence(reconciliation, review, start="2018-01-02")
    assert result["unresolved_candidates"] == [dict(reconciliation["unresolved_candidates"][0],
                                                   record_date="2008-12-26")]
    assert result["actions"].empty and result["original_resolution_count"] == 0
    audit = result["undated_record_date_resolution"][0]
    assert audit["evidence"]["quality_grade"] == "A-original-document"
    assert audit["evidence"]["source_publication_date"] == "2013-02-05"
    assert audit["evidence"]["source_pages"] == [3, 6, 8]
    assert result["undated_record_date_resolution_count"] == 1
    assert reconciliation["unresolved_candidates"][0]["record_date"] is None


@pytest.mark.parametrize("change", [
    {"source_refs": ["https://example.com/report.PDF"]},
    {"source_refs": ["http://static.cninfo.com.cn/report.PDF"]},
    {"source_refs": ["https://user@static.cninfo.com.cn/report.PDF"]},
    {"source_publication_date": None}, {"source_publication_date": "bad-date"},
    {"source_publication_date": "2013-02-04"}, {"source_publication_date": 20130205},
    {"source_publication_date": "2013-02-05T00:00:00+08:00"},
    {"source_pages": []}, {"source_pages": [0]}, {"source_pages": [True]},
    {"source_pages": [1.5]}, {"source_pages": [10]},
    {"source_refs": ["https://static.cninfo.com.cn/report.PDF", "https://www.sse.com.cn/report.PDF"]},
])
def test_original_undated_record_requires_official_source_real_publication_and_physical_pages(change):
    reconciliation, review = original_undated_record_fixture()
    review["undated_record_dates"][0].update(change)
    with pytest.raises(ValueError, match="undated-record"):
        module().apply_original_action_evidence(reconciliation, review)


def test_undated_ex_only_restores_exact_ex_and_preserves_unknown_record_and_raw_terms():
    mod = module()
    reconciliation, review = undated_ex_fixture()
    reconciliation["undated_record_date_resolution"] = [dict(resolution_id="earlier-record")]
    reconciliation["undated_record_date_resolution_count"] = 1
    result = mod.apply_original_action_evidence(reconciliation, review, start="2018-01-02", end="2026-10-23")
    assert result["unresolved_candidates"] == [dict(reconciliation["unresolved_candidates"][0],
                                                   ex_date="1992-03-09")]
    assert result["actions"].empty and result["original_resolution_count"] == 0
    assert result["undated_record_date_resolution"] == reconciliation["undated_record_date_resolution"]
    audit = result["undated_ex_date_resolution"][0]
    assert audit["evidence"]["quality_grade"] == "B-independent-tables"
    assert audit["prior_ex_date"] is None and audit["ex_date"] == "1992-03-09"
    assert result["undated_ex_date_resolution_count"] == 1
    assert reconciliation["unresolved_candidates"][0]["ex_date"] is None
    again = mod.apply_original_action_evidence(result, review)
    assert again["unresolved_candidates"] == result["unresolved_candidates"]
    assert again["undated_ex_date_resolution"] == result["undated_ex_date_resolution"]


@pytest.mark.parametrize("change", ["value", "missing-field", "extra-field", "mixed-version", "missing-version"])
def test_undated_ex_requires_every_complete_raw_version_to_match(change):
    reconciliation, review = undated_ex_fixture()
    versions = reconciliation["unresolved_candidates"][0]["vendor_versions"]
    if change == "value":
        versions[0]["raw"]["cash_div_tax"] = 9
    elif change == "missing-field":
        versions[0]["raw"].pop("ann_date")
    elif change == "extra-field":
        versions[0]["raw"]["unknown"] = None
    elif change == "mixed-version":
        versions.append(dict(raw=dict(versions[0]["raw"], imp_ann_date="19920330")))
    else:
        versions.clear()
    result = module().apply_original_action_evidence(reconciliation, review)
    assert result["unresolved_candidates"] == reconciliation["unresolved_candidates"]
    assert result["undated_ex_date_resolution_count"] == 0


@pytest.mark.parametrize("change", [
    {"source_refs": ["https://sina.com.cn/one"]},
    {"source_refs": ["https://sina.com.cn/one", "https://vip.sina.com.cn/two"]},
    {"source_refs": ["http://sina.com.cn/one", "https://dzh.com.cn/two"]},
    {"quality_grade": "A-original-document"}, {"ex_date": "bad-date"}, {"ex_date": True},
])
def test_undated_ex_requires_two_independent_https_tables(change):
    reconciliation, review = undated_ex_fixture()
    review["undated_ex_dates"][0].update(change)
    with pytest.raises(ValueError, match="undated-ex"):
        module().apply_original_action_evidence(reconciliation, review)


@pytest.mark.parametrize("field", ["record_date", "ex_date"])
def test_undated_date_evidence_rejects_different_known_date_without_overwriting(field):
    reconciliation, review = undated_record_fixture() if field == "record_date" else undated_ex_fixture()
    candidate = reconciliation["unresolved_candidates"][0]
    candidate[field] = "1994-04-12" if field == "record_date" else "1992-03-10"
    with pytest.raises(ValueError, match="undated-.*known-date-conflict"):
        module().apply_original_action_evidence(reconciliation, review)
    assert candidate[field] in {"1994-04-12", "1992-03-10"}


@pytest.mark.parametrize("ex_date,blocked", [("1992-03-09", False), ("2018-01-03", True)])
def test_undated_ex_scope_uses_evidenced_date_not_old_report_or_implementation_year(ex_date, blocked):
    mod = module()
    reconciliation, review = undated_ex_fixture(ex_date=ex_date)
    result = mod.apply_original_action_evidence(reconciliation, review)
    dates = pd.bdate_range("2018-01-02", periods=3)
    held = pd.DataFrame([dict(symbol="SH600602", trade_date=dates[0], shares=100)])
    assert bool(len(mod.audit_held_action_conflicts(held, result["unresolved_candidates"], dates))) is blocked
    assert result["unresolved_candidates"][0]["record_date"] is None


@pytest.mark.parametrize("record_date", ["1992-03-06", "1992-03-09"])
def test_combined_undated_evidence_restores_each_date_separately_and_rejects_reversed_dates(record_date):
    reconciliation, review = undated_ex_fixture()
    evidence = dict(review["undated_ex_dates"][0], record_date=record_date)
    evidence.pop("ex_date")
    review["undated_record_dates"] = [evidence]
    if record_date == "1992-03-09":
        with pytest.raises(ValueError, match="undated-ex.*date"):
            module().apply_original_action_evidence(reconciliation, review)
        assert reconciliation["unresolved_candidates"][0]["record_date"] is None
    else:
        mod = module()
        result = mod.apply_original_action_evidence(reconciliation, review)
        assert result["unresolved_candidates"][0]["record_date"] == record_date
        assert result["unresolved_candidates"][0]["ex_date"] == "1992-03-09"
        assert result["undated_record_date_resolution_count"] == result["undated_ex_date_resolution_count"] == 1
        assert mod.apply_original_action_evidence(result, review)["unresolved_candidates"] == result["unresolved_candidates"]


def test_undated_ex_rejects_duplicate_evidence_and_preserves_other_symbols():
    reconciliation, review = undated_ex_fixture()
    evidence = review["undated_ex_dates"][0]
    with pytest.raises(ValueError, match="undated-ex.*duplicate"):
        module().apply_original_action_evidence(reconciliation, dict(review, undated_ex_dates=[evidence, evidence]))
    result = module().apply_original_action_evidence(reconciliation, review, symbols=[SYMBOL])
    assert result["unresolved_candidates"] == reconciliation["unresolved_candidates"]
    assert result["undated_ex_date_resolution_count"] == 0


def third_party_fixture(with_action=False, **changes):
    raw = dict(ts_code="600001.SH", end_date="20231231", ann_date="20240501",
        div_proc="实施", stk_div=.3, stk_bo_rate=None, stk_co_rate=.3, cash_div=None,
        cash_div_tax=None, record_date="20240517", ex_date="20240520", pay_date=None,
        div_listdate="20240522", imp_ann_date="20240501")
    entry = dict(symbol=SYMBOL, vendor_event_date="2024-05-20", approved_raw_signatures=[raw.copy()],
        ordinary_role="secondary-market-holder-not-creditor", purpose="third-party-only-capitalization",
        ordinary_original_share_increment=0, ordinary_old_shares_deducted=0, status="documented",
        quality_grade="A-original-document", source_title="重整增股仅分配第三方的官方实施公告",
        source_ref="https://static.cninfo.com.cn/finalpage/2024-05-01/123.PDF",
        source_publication_date="2024-05-01", source_pages=[1, 2])
    entry.update(changes)
    version = dict(raw=raw.copy(), source_ref="tushare-compatible/dividend/synthetic",
        cash_dividend_per_pre_action_share=None, share_multiplier="1.3",
        exclusion_reasons=["missing-gross-cash-dividend"])
    candidate = dict(symbol=SYMBOL, ex_date="2024-05-20", record_date="2024-05-17",
        vendor_cash_per_share=None, vendor_share_multiplier=1.3,
        reasons=["vendor-unknown-or-invalid-terms"], vendor_versions=[version])
    actions = pd.DataFrame()
    if with_action:
        action = local_action(cash_per_share=0., stock_bonus_rate=0., capital_conversion_rate=.3,
            action_requires_manual_review=True, action_audit_status="conflict")
        actions = pd.DataFrame([action])
        entry["approved_effective_action"] = {k: action[k] for k in
            ("symbol", "ex_date", "cash_per_share", "share_multiplier", "source_ref")}
    reconciliation = dict(actions=actions, unresolved_candidates=[candidate], comparisons=[dict(candidate)],
        provider_records=[version], counts={"conflict": 1})
    return reconciliation, dict(events=[], third_party_capitalizations=[entry])


def test_third_party_capitalization_moves_candidate_to_audit_without_fabricating_action_or_cash():
    mod = module()
    reconciliation, review = third_party_fixture()
    result = mod.apply_original_action_evidence(reconciliation, review)
    assert result["unresolved_candidates"] == [] and result["actions"].empty
    assert result["comparisons"] == reconciliation["comparisons"]
    assert result["provider_records"] == reconciliation["provider_records"]
    assert result["counts"] == {"conflict": 1} and result["original_resolution_count"] == 0
    audit = result["third_party_capitalization_resolution"][0]
    assert audit["vendor_event_date"] == "2024-05-20"
    assert audit["prior_candidates"] == reconciliation["unresolved_candidates"]
    assert audit["removed_effective_action"] is None
    assert audit["prior_candidates"][0]["vendor_versions"][0]["raw"]["cash_div_tax"] is None
    assert audit["evidence"] == review["third_party_capitalizations"][0]
    assert not result["requires_cached_share_unit_refresh"]
    again = mod.apply_original_action_evidence(result, review)
    assert again["third_party_capitalization_resolution"] == result["third_party_capitalization_resolution"]
    assert len(reconciliation["unresolved_candidates"]) == 1


def test_third_party_exact_effective_action_removal_keeps_original_terms_and_sticky_unit_refresh():
    mod = module()
    reconciliation, review = third_party_fixture(with_action=True)
    result = mod.apply_original_action_evidence(reconciliation, review)
    assert result["actions"].empty and result["unresolved_candidates"] == []
    removed = result["third_party_capitalization_resolution"][0]["removed_effective_action"]
    assert removed["cash_per_share"] == 0 and removed["share_multiplier"] == 1.3
    assert removed["source_ref"] == "eastmoney/sharebonus" and removed["action_requires_manual_review"]
    assert result["requires_cached_share_unit_refresh"] and not result["share_unit_refresh_applied"]
    assert result["share_unit_refresh_events"] == [dict(symbol=SYMBOL, ex_date="2024-05-20")]
    again = mod.apply_original_action_evidence(result, review)
    assert again["requires_cached_share_unit_refresh"] and again["third_party_capitalization_resolution_count"] == 1
    assert len(reconciliation["actions"]) == 1


def test_third_party_zero_action_removal_does_not_request_unnecessary_unit_refresh():
    reconciliation, review = third_party_fixture(with_action=True)
    reconciliation["actions"].loc[0, ["share_multiplier", "capital_conversion_rate"]] = [1., 0.]
    review["third_party_capitalizations"][0]["approved_effective_action"]["share_multiplier"] = 1.
    result = module().apply_original_action_evidence(reconciliation, review)
    assert result["actions"].empty and not result["requires_cached_share_unit_refresh"]


def test_third_party_effective_action_needs_current_provider_proof_and_cannot_override_full_original():
    reconciliation, review = third_party_fixture(with_action=True)
    reconciliation["unresolved_candidates"] = reconciliation["comparisons"] = []
    with pytest.raises(ValueError, match="third-party-capitalization"):
        module().apply_original_action_evidence(reconciliation, review)
    reconciliation, review = third_party_fixture()
    review["events"] = original_action_review(symbol=SYMBOL, ex_date="2024-05-20",
        record_date="2024-05-17", pay_date="2024-05-20", share_available_date="2024-05-22",
        source_ref="https://static.cninfo.com.cn/finalpage/2024-05-01/123.PDF",
        source_publication_date="2024-05-01", cash_per_share=0.)["events"]
    with pytest.raises(ValueError, match="third-party-capitalization-protected-original"):
        module().apply_original_action_evidence(reconciliation, review)


@pytest.mark.parametrize("change", ["missing-approval", "source", "shares", "cash", "A-grade", "A-source", "A-resolution"])
def test_third_party_cannot_remove_other_effective_action_or_prior_original_resolution(change):
    reconciliation, review = third_party_fixture(with_action=True)
    if change == "missing-approval":
        review["third_party_capitalizations"][0].pop("approved_effective_action")
    else:
        field, value = {"source": ("source_ref", "another-provider"), "shares": ("share_multiplier", 1.300001),
            "cash": ("cash_per_share", .01), "A-grade": ("quality_grade", "A-original-document"),
            "A-source": ("original_action_source_ref", "https://www.sse.com.cn/original.pdf"),
            "A-resolution": ("original_resolution_id", "existing-original")}[change]
        reconciliation["actions"].loc[0, field] = value
    with pytest.raises(ValueError, match="third-party-capitalization"):
        module().apply_original_action_evidence(reconciliation, review)
    assert len(reconciliation["actions"]) == len(reconciliation["unresolved_candidates"]) == 1


@pytest.mark.parametrize("where", ["candidate", "comparison", "independent", "normalized-version", "independent-version"])
def test_third_party_rejects_same_day_positive_cash_from_any_independent_plan(where):
    reconciliation, review = third_party_fixture()
    if where == "candidate":
        reconciliation["unresolved_candidates"][0]["vendor_cash_per_share"] = .01
    elif where == "comparison":
        reconciliation["comparisons"].append(dict(symbol=SYMBOL, ex_date="2024-05-20", cash_per_share=.01))
    elif where == "independent":
        reconciliation["independent_comparisons"] = [dict(symbol=SYMBOL, ex_date="2024-05-20",
                                                          independent_cash_per_share=.01)]
    elif where == "normalized-version":
        reconciliation["unresolved_candidates"][0]["vendor_versions"][0]["cash_dividend_per_pre_action_share"] = .01
    else:
        reconciliation["unresolved_candidates"][0]["vendor_versions"][0]["independent_cash_evidence"] = dict(cash_per_share=.01)
    with pytest.raises(ValueError, match="third-party-capitalization"):
        module().apply_original_action_evidence(reconciliation, review)


@pytest.mark.parametrize("conflict", ["additional-bonus-plan", "different-record-date", "implemented-conflict", "malformed-version"])
def test_third_party_cannot_swallow_independent_zero_cash_share_or_date_conflicts(conflict):
    reconciliation, review = third_party_fixture(with_action=True)
    version = dict(source_ref="https://money.finance.sina.com.cn/synthetic", cash_dividend_per_pre_action_share=0.,
        share_multiplier=1.3, stock_bonus_rate=0., capital_conversion_rate=.3, record_date="2024-05-17")
    independent = dict(symbol=SYMBOL, ex_date="2024-05-20", reasons=[], vendor_versions=[version])
    if conflict == "additional-bonus-plan":
        independent["vendor_versions"].append(dict(version, stock_bonus_rate=.3, capital_conversion_rate=0.))
    elif conflict == "different-record-date":
        independent["vendor_versions"].append(dict(version, record_date="2024-05-16"))
    elif conflict == "implemented-conflict":
        independent["reasons"] = ["vendor-implemented-conflict"]
    else:
        independent["vendor_versions"] = [None]
    reconciliation["independent_comparisons"] = [independent]
    with pytest.raises(ValueError, match="third-party-capitalization.*independent"):
        module().apply_original_action_evidence(reconciliation, review)
    assert len(reconciliation["actions"]) == len(reconciliation["unresolved_candidates"]) == 1


def test_third_party_keeps_single_nonconflicting_independent_table_without_changing_its_audit():
    reconciliation, review = third_party_fixture(with_action=True)
    independent = dict(symbol=SYMBOL, ex_date="2024-05-20", reasons=["local-vendor-share-conflict"],
        vendor_versions=[dict(source_ref="https://money.finance.sina.com.cn/synthetic",
                              cash_dividend_per_pre_action_share=0., share_multiplier=1.300001)])
    reconciliation["independent_comparisons"] = [independent]
    result = module().apply_original_action_evidence(reconciliation, review)
    assert result["actions"].empty and result["independent_comparisons"] == [independent]


def test_third_party_rejects_independent_single_bonus_filled_into_previously_unknown_components():
    mod = module()
    _, review = third_party_fixture(with_action=True)
    raw = review["third_party_capitalizations"][0]["approved_raw_signatures"][0]
    report = normalized_dividend_report(cash_dividend_per_pre_action_share=None,
        stock_bonus_rate="0", capital_conversion_rate="0.3", raw=raw,
        exclusion_reasons=["missing-gross-cash-dividend"])
    local = pd.DataFrame([local_action(cash_per_share=0.)])
    independent = independent_action(cash_per_share=0., stock_bonus_rate=.3, capital_conversion_rate=0.)
    compared = mod.reconcile_corporate_actions(local, report, independent_actions=[independent])
    assert compared["actions"].iloc[0].stock_bonus_rate == .3
    assert compared["independent_comparisons"][0]["reasons"] == []
    with pytest.raises(ValueError, match="third-party-capitalization.*independent"):
        mod.apply_original_action_evidence(compared, review)


@pytest.mark.parametrize("where", ["missing-raw", "mixed-versions", "other-candidate", "other-comparison"])
def test_third_party_requires_all_same_day_provider_raw_versions_to_be_approved(where):
    reconciliation, review = third_party_fixture()
    candidate = reconciliation["unresolved_candidates"][0]
    different = dict(raw=dict(candidate["vendor_versions"][0]["raw"], ann_date="20240502"))
    if where == "missing-raw":
        candidate["vendor_versions"][0].pop("raw")
    elif where == "mixed-versions":
        candidate["vendor_versions"].append(different)
    else:
        other = dict(candidate, vendor_versions=[different])
        reconciliation["unresolved_candidates" if where == "other-candidate" else "comparisons"].append(other)
    with pytest.raises(ValueError, match="third-party-capitalization"):
        module().apply_original_action_evidence(reconciliation, review)


def test_third_party_keeps_other_days_symbols_and_revalidates_new_plans_on_reentry():
    mod = module()
    reconciliation, review = third_party_fixture()
    candidate = reconciliation["unresolved_candidates"][0]
    others = [dict(candidate, symbol="SH600002"), dict(candidate, ex_date="2024-05-21"), dict(candidate, ex_date=None)]
    reconciliation["unresolved_candidates"].extend(others)
    result = mod.apply_original_action_evidence(reconciliation, review)
    assert result["unresolved_candidates"] == others
    result["unresolved_candidates"].append(dict(candidate, independent_cash_per_share=.01))
    with pytest.raises(ValueError, match="third-party-capitalization"):
        mod.apply_original_action_evidence(result, review)


def test_third_party_accepts_multiple_explicitly_approved_raw_versions_without_changing_them():
    reconciliation, review = third_party_fixture()
    entry = review["third_party_capitalizations"][0]
    another = dict(entry["approved_raw_signatures"][0], ann_date="20240502")
    entry["approved_raw_signatures"].append(another)
    reconciliation["unresolved_candidates"][0]["vendor_versions"].append(dict(raw=another.copy()))
    result = module().apply_original_action_evidence(reconciliation, review)
    assert result["unresolved_candidates"] == []
    audit = result["third_party_capitalization_resolution"][0]
    assert len(audit["prior_candidates"][0]["vendor_versions"]) == 2
    assert audit["prior_candidates"] == reconciliation["unresolved_candidates"]


@pytest.mark.parametrize("change", [
    {"ordinary_role": "all-shareholders"}, {"purpose": "ordinary-capital-conversion"},
    {"ordinary_original_share_increment": .1}, {"ordinary_old_shares_deducted": .1},
    {"ordinary_original_share_increment": False}, {"status": "unverified"},
    {"quality_grade": "B-independent-tables"}, {"source_ref": "https://example.com/a.pdf"},
    {"source_ref": "http://static.cninfo.com.cn/a.pdf"},
    {"source_publication_date": "2024-05-02"}, {"source_publication_date": None},
    {"source_pages": []}, {"source_pages": [True]}, {"source_pages": [0]},
    {"approved_raw_signatures": []}, {"vendor_event_date": "bad-date"},
])
def test_third_party_requires_explicit_zero_rights_and_verified_official_scope(change):
    reconciliation, review = third_party_fixture(**change)
    with pytest.raises(ValueError, match="third-party-capitalization"):
        module().apply_original_action_evidence(reconciliation, review)


@pytest.mark.parametrize("field", ["cash_div_tax", "cash_div"])
def test_third_party_never_approves_a_positive_cash_raw_plan(field):
    reconciliation, review = third_party_fixture()
    review["third_party_capitalizations"][0]["approved_raw_signatures"][0][field] = "0.00000000000000001"
    with pytest.raises(ValueError, match="third-party-capitalization"):
        module().apply_original_action_evidence(reconciliation, review)


def test_third_party_accepts_later_original_proof_and_rejects_duplicate_authorizations():
    reconciliation, review = third_party_fixture(source_publication_date="2025-01-02",
        source_ref="https://static.cninfo.com.cn/finalpage/2025-01-02/123.PDF")
    result = module().apply_original_action_evidence(reconciliation, review)
    assert result["third_party_capitalization_resolution"][0]["evidence"]["source_publication_date"] == "2025-01-02"
    entry = review["third_party_capitalizations"][0]
    for entries in ({}, [entry, entry], [dict(entry, approved_raw_signatures=entry["approved_raw_signatures"] * 2)]):
        with pytest.raises(ValueError, match="third-party-capitalization"):
            module().apply_original_action_evidence(reconciliation, dict(review, third_party_capitalizations=entries))


def test_third_party_normalizer_reconciliation_chain_keeps_complete_provider_raw_for_matching():
    reconciliation, review = third_party_fixture()
    raw = review["third_party_capitalizations"][0]["approved_raw_signatures"][0]
    spec = importlib.util.spec_from_file_location("third_party_normalizer", SOURCE.with_name("h1_tushare.py"))
    normalizer = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(normalizer)
    report = normalizer.normalize_dividend_records([raw], start="20240101", end="20241231")
    mod = module()
    compared = mod.reconcile_corporate_actions(pd.DataFrame(), report)
    assert compared["unresolved_candidates"][0]["vendor_versions"][0]["raw"] == raw
    result = mod.apply_original_action_evidence(compared, review)
    assert result["unresolved_candidates"] == [] and result["actions"].empty
    assert report["records"][0]["raw"] == raw


@pytest.mark.parametrize("scope", [dict(symbols=["SH600002"]), dict(start="2024-05-21"), dict(end="2024-05-19")])
def test_third_party_role_evidence_respects_requested_scope(scope):
    reconciliation, review = third_party_fixture(with_action=True)
    result = module().apply_original_action_evidence(reconciliation, review, **scope)
    assert len(result["actions"]) == 1 and result["unresolved_candidates"] == reconciliation["unresolved_candidates"]
    assert result["third_party_capitalization_resolution_count"] == 0


def test_dividend_match_fills_dates_and_keeps_tax_components_without_default_par():
    result = module().reconcile_corporate_actions(pd.DataFrame([local_action()]),
                                                 normalized_dividend_report())
    row = result["actions"].iloc[0]
    assert row.cash_per_share == .6 and row.share_multiplier == 1.3
    assert row.pay_date == pd.Timestamp("2024-05-21")
    assert row.share_available_date == pd.Timestamp("2024-05-22")
    assert row.record_date == pd.Timestamp("2024-05-17")
    assert row.stock_bonus_rate == .1 and row.capital_conversion_rate == .2
    assert pd.isna(row.bonus_tax_par_value_per_share)
    assert not row.action_requires_manual_review and row.action_audit_status == "matched"


def test_vendor_only_can_match_complete_independent_action_without_local_key():
    result = module().reconcile_corporate_actions(pd.DataFrame(), normalized_dividend_report(),
                                                 independent_actions=[independent_action()])
    row = result["actions"].iloc[0]
    assert row.cash_per_share == .6 and row.share_multiplier == 1.3
    assert pd.isna(row.local_cash_per_share)
    assert row.independent_cash_per_share == .6
    assert row.independent_action_source_ref.startswith("https://money.finance.sina.com.cn/")
    assert row.pay_date == pd.Timestamp("2024-05-21") and row.record_date == pd.Timestamp("2024-05-17")
    assert not row.action_requires_manual_review
    assert row.action_audit_status == "vendor-independent-matched"
    assert not result["unresolved_candidates"]


def test_independent_material_difference_is_not_erased_by_later_vendor_local_agreement():
    result = module().reconcile_corporate_actions(pd.DataFrame([local_action()]),
        normalized_dividend_report(), independent_actions=[independent_action(cash_per_share=.7)])
    row = result["actions"].iloc[0]
    assert row.cash_per_share == .6 and row.independent_cash_per_share == .7
    assert row.action_requires_manual_review and row.independent_action_conflicted
    assert "independent-action-conflict" in row.action_audit_flags
    assert pd.isna(row.pay_date) and pd.isna(row.record_date)
    assert result["unresolved_candidates"]


def test_independent_share_terms_must_match_before_dates_are_imported():
    row = module().reconcile_corporate_actions(pd.DataFrame([local_action()]),
        normalized_dividend_report(), independent_actions=[independent_action(share_multiplier=1.4,
            capital_conversion_rate=.3)])["actions"].iloc[0]
    assert row.share_multiplier == 1.3 and row.independent_share_multiplier == 1.4
    assert row.action_requires_manual_review and pd.isna(row.record_date)


def test_independent_sparse_scope_does_not_mark_unqueried_local_keys_unresolved():
    other = local_action(symbol="SH600002", ex_date="2024-05-21", cash_per_share=.2, share_multiplier=1.)
    result = module().reconcile_corporate_actions(pd.DataFrame([local_action(), other]),
        independent_actions=[independent_action()])
    kept = result["actions"][result["actions"].symbol.eq("SH600002")].iloc[0]
    assert kept.cash_per_share == .2 and not kept.action_requires_manual_review
    assert all(c["symbol"] != "SH600002" for c in result["comparisons"])


def test_independent_source_with_unknown_amount_does_not_create_zero_action():
    result = module().reconcile_corporate_actions(pd.DataFrame(), normalized_dividend_report(),
        independent_actions=[independent_action(cash_per_share=None)])
    row = result["actions"].iloc[0]
    assert row.cash_per_share == .6 and row.action_requires_manual_review
    assert pd.isna(row.independent_cash_per_share)


@pytest.mark.parametrize("local_changes,vendor_changes", [
    ({"cash_per_share": .1}, {"cash_dividend_per_pre_action_share": "0.10000000000000002"}),
    ({}, {"share_multiplier": "1.3000000000000003"}),
    ({"stock_bonus_rate": .1, "capital_conversion_rate": .2},
     {"stock_bonus_rate": "0.10000000000000002", "capital_conversion_rate": "0.20000000000000004"}),
])
def test_reconciliation_uses_same_field_tolerance_during_later_date_fill(local_changes, vendor_changes):
    local = local_action(**local_changes)
    row = module().reconcile_corporate_actions(pd.DataFrame([local]),
        normalized_dividend_report(**vendor_changes))["actions"].iloc[0]
    assert row.cash_per_share == local["cash_per_share"]
    assert row.share_multiplier == local["share_multiplier"]
    assert not row.action_requires_manual_review and row.action_audit_status == "matched"
    assert row.pay_date == pd.Timestamp("2024-05-21")


@pytest.mark.parametrize("local_changes,vendor_changes,flag", [
    ({}, {"cash_dividend_per_pre_action_share": "0.600001"}, "local-vendor-cash-conflict"),
    ({"stock_bonus_rate": .1, "capital_conversion_rate": .2},
     {"stock_bonus_rate": "0.10001", "capital_conversion_rate": "0.19999"}, "stock_bonus_rate-conflict"),
    ({"bonus_tax_par_value_per_share": 1., "bonus_tax_basis_source_ref": "official/par"},
     {"bonus_tax_par_value_per_share": "1.000000001", "bonus_tax_basis_source_ref": "official/par"},
     "bonus_tax_par_value_per_share-conflict"),
])
def test_float_fix_does_not_relax_real_cash_tax_component_or_par_value_conflicts(local_changes, vendor_changes, flag):
    row = module().reconcile_corporate_actions(pd.DataFrame([local_action(**local_changes)]),
        normalized_dividend_report(**vendor_changes))["actions"].iloc[0]
    assert row.action_requires_manual_review and flag in row.action_audit_flags
    assert pd.isna(row.pay_date) and pd.isna(row.record_date)


@pytest.mark.parametrize("changes,flag", [
    ({"cash_dividend_per_pre_action_share": "0.7"}, "local-vendor-cash-conflict"),
    ({"share_multiplier": "1.4", "capital_conversion_rate": "0.3"}, "local-vendor-share-conflict"),
])
def test_dividend_disagreement_keeps_local_terms_and_does_not_import_dates(changes, flag):
    result = module().reconcile_corporate_actions(pd.DataFrame([local_action()]),
                                                 normalized_dividend_report(**changes))
    row = result["actions"].iloc[0]
    assert row.cash_per_share == .6 and row.share_multiplier == 1.3
    assert pd.isna(row.pay_date) and pd.isna(row.share_available_date)
    assert row.action_requires_manual_review and flag in row.action_audit_flags
    assert result["comparisons"][0]["local_cash_per_share"] == .6
    assert len(result["unresolved_candidates"]) == 1


def test_matching_partial_dividend_can_supply_known_date_without_guessing_missing_pay():
    report = normalized_dividend_report(cash_available_date=None,
                                        exclusion_reasons=["missing-pay-date"])
    row = module().reconcile_corporate_actions(pd.DataFrame([local_action()]), report)["actions"].iloc[0]
    assert pd.isna(row.pay_date)
    assert row.share_available_date == pd.Timestamp("2024-05-22")
    assert not row.cash_pay_date_known and row.share_availability_known


def test_existing_documented_date_or_tax_basis_is_never_overwritten():
    local = local_action(pay_date="2024-05-23", bonus_tax_par_value_per_share=.5,
                         bonus_tax_basis_source_ref="official/par-value")
    row = module().reconcile_corporate_actions(pd.DataFrame([local]),
                                              normalized_dividend_report())["actions"].iloc[0]
    assert row.pay_date == pd.Timestamp("2024-05-23")
    assert row.bonus_tax_par_value_per_share == .5
    assert row.bonus_tax_basis_source_ref == "official/par-value"
    assert row.action_requires_manual_review
    assert "pay-date-conflict" in row.action_audit_flags
    assert pd.isna(row.record_date) and pd.isna(row.share_available_date)


def test_vendor_only_action_is_preserved_and_flagged_for_actual_entitlement_review():
    row = module().reconcile_corporate_actions(pd.DataFrame(),
                                              normalized_dividend_report())["actions"].iloc[0]
    assert row.cash_per_share == .6 and row.share_multiplier == 1.3
    assert row.action_requires_manual_review
    assert row.action_audit_status == "vendor-only"


def test_unknown_vendor_only_terms_stay_unresolved_instead_of_becoming_zero_action():
    report = normalized_dividend_report(cash_dividend_per_pre_action_share=None,
        exclusion_reasons=["missing-gross-cash-dividend"])
    result = module().reconcile_corporate_actions(pd.DataFrame(), report)
    assert result["actions"].empty
    assert len(result["unresolved_candidates"]) == 1
    assert "vendor-unknown-or-invalid-terms" in result["unresolved_candidates"][0]["reasons"]
    assert "vendor-implemented-conflict" not in result["unresolved_candidates"][0]["reasons"]


def test_component_derivation_lineage_survives_market_action_merge():
    report = normalized_dividend_report(stock_bonus_rate="0", capital_conversion_rate="0.3",
        stock_component_source="derived-total-minus-capital-conversion", derived_fields=["stock_bonus_rate"])
    row = module().reconcile_corporate_actions(pd.DataFrame([local_action()]), report)["actions"].iloc[0]
    assert row.stock_bonus_rate == 0 and row.capital_conversion_rate == .3
    assert row.stock_component_source == "derived-total-minus-capital-conversion"
    assert row.derived_fields == ("stock_bonus_rate",)


def test_implemented_vendor_conflicts_do_not_select_a_version_or_pay_twice():
    report = normalized_dividend_report(exclusion_reasons=["implemented-action-conflict"])
    other = dict(report["records"][0], row_index=1, stock_bonus_rate="0.2",
                 capital_conversion_rate="0.1")
    report["records"].append(other)
    result = module().reconcile_corporate_actions(pd.DataFrame([local_action()]), report)
    assert len(result["actions"]) == 1
    row = result["actions"].iloc[0]
    assert row.action_requires_manual_review and pd.isna(row.pay_date)
    assert "vendor-implemented-conflict" in row.action_audit_flags


def test_held_action_conflict_audit_only_blocks_real_pre_action_holdings():
    mod = module()
    result = mod.reconcile_corporate_actions(pd.DataFrame([local_action()]),
        normalized_dividend_report(cash_dividend_per_pre_action_share="0.7"))
    dates = pd.bdate_range("2024-05-16", "2024-05-22")
    no_right = pd.DataFrame([dict(symbol=SYMBOL, trade_date="2024-05-20", shares=100)])
    assert mod.audit_held_action_conflicts(no_right, result["unresolved_candidates"], dates).empty
    held = pd.DataFrame([dict(symbol=SYMBOL, trade_date="2024-05-17", shares=100)])
    audit = mod.audit_held_action_conflicts(held, result["unresolved_candidates"], dates)
    assert len(audit) == 1 and audit.iloc[0].blocks_confirmation


def test_action_conflict_uses_record_date_even_when_sold_before_ex_date():
    mod = module()
    candidate = dict(symbol=SYMBOL, ex_date="2024-05-20", record_date="2024-05-16",
                     reasons=["local-vendor-cash-conflict"])
    dates = pd.bdate_range("2024-05-16", "2024-05-22")
    sold = pd.DataFrame([dict(symbol=SYMBOL, trade_date="2024-05-16", shares=100)])
    assert len(mod.audit_held_action_conflicts(sold, [candidate], dates)) == 1
    bought_after_record = pd.DataFrame([dict(symbol=SYMBOL, trade_date="2024-05-17", shares=100)])
    assert mod.audit_held_action_conflicts(bought_after_record, [candidate], dates).empty


def test_missing_record_date_only_blocks_previously_held_possible_entitlements():
    mod = module()
    candidate = dict(symbol=SYMBOL, ex_date="2024-05-20", record_date=None,
                     reasons=["vendor-unknown-or-invalid-terms"])
    dates = pd.bdate_range("2024-05-16", "2024-05-22")
    held = pd.DataFrame([dict(symbol=SYMBOL, trade_date="2024-05-16", shares=100)])
    assert len(mod.audit_held_action_conflicts(held, [candidate], dates)) == 1
    bought_later = pd.DataFrame([dict(symbol=SYMBOL, trade_date="2024-05-21", shares=100)])
    assert mod.audit_held_action_conflicts(bought_later, [candidate], dates).empty


def test_implemented_zero_entitlement_without_ex_date_is_retained_without_material_block():
    report = normalized_dividend_report(ex_date=None, cash_dividend_per_pre_action_share="0",
        share_multiplier="1", exclusion_reasons=["invalid-ex-date"])
    result = module().reconcile_corporate_actions(pd.DataFrame(), report)
    assert result["actions"].empty and not result["unresolved_candidates"]
    assert len(report["records"]) == 1


def test_missing_vendor_cache_is_a_held_symbol_coverage_issue_not_a_zero_distribution():
    report = dict(records=[], actions=[], cache_sources=[dict(symbol="600001.SH", status="missing-cache")])
    result = module().reconcile_corporate_actions(pd.DataFrame(), report)
    assert result["actions"].empty and len(result["unresolved_candidates"]) == 1


def test_market_loader_can_reconcile_dividend_report_without_changing_local_raw_units(tmp_path):
    root, qlib, dates = fixture(tmp_path)
    report = normalized_dividend_report(ex_date=str(dates[125].date()),
        record_date=str(dates[124].date()), cash_available_date=str(dates[127].date()),
        share_available_date=str(dates[126].date()), cash_dividend_per_pre_action_share="1",
        share_multiplier="2", stock_bonus_rate="0.4", capital_conversion_rate="0.6")
    out = module().load_market_inputs(root, qlib_root=qlib, start=dates[120], end=dates[126],
                                      dividend_report=report)
    action = out.corporate_actions.iloc[0]
    assert action.pay_date == dates[127] and action.cash_per_share == 1.
    assert action.stock_bonus_rate == .4 and action.capital_conversion_rate == .6
    assert out.audit["corporate_action_reconciliation"]["counts"]["matched"] == 1


def test_market_loader_passes_independent_actions_and_keeps_cash_evidence_source(tmp_path):
    root, qlib, dates = fixture(tmp_path)
    terms = dict(ex_date=str(dates[125].date()), record_date=str(dates[124].date()),
        share_available_date=str(dates[126].date()), share_multiplier=2.,
        stock_bonus_rate=.4, capital_conversion_rate=.6)
    report = normalized_dividend_report(**{k: str(v) if isinstance(v, float) else v for k, v in terms.items()},
        cash_dividend_per_pre_action_share="1", cash_available_date=str(dates[127].date()))
    out = module().load_market_inputs(root, qlib_root=qlib, start=dates[120], end=dates[126],
        dividend_report=report, independent_actions=[independent_action(**terms, cash_per_share=1.)])
    row = out.corporate_actions.iloc[0]
    assert row.cash_per_share == 1. and row.share_multiplier == 2.
    assert row.pay_date == dates[127] and row.record_date == dates[124]
    assert row.independent_action_source_ref.startswith("https://money.finance.sina.com.cn/")
    assert not row.action_requires_manual_review


def test_market_loader_applies_original_action_resolution_before_constructing_bars(tmp_path):
    root, qlib, dates = fixture(tmp_path)
    pub = str(dates[123].date())
    review = original_action_review(symbol=SYMBOL, ex_date=str(dates[125].date()),
        record_date=str(dates[124].date()), pay_date=str(dates[125].date()),
        share_available_date=str(dates[126].date()), source_publication_date=pub,
        source_ref=f"https://static.cninfo.com.cn/finalpage/{pub}/123.PDF",
        cash_per_share=1.1, share_multiplier=2., stock_bonus_rate=0., capital_conversion_rate=1.)
    out = module().load_market_inputs(root, qlib_root=qlib, start=dates[120], end=dates[126],
                                      original_action_review=review)
    assert out.corporate_actions.iloc[0].cash_per_share == 1.1
    assert out.corporate_actions.iloc[0].action_audit_status == "original-document-resolved"
    assert out.audit["corporate_action_reconciliation"]["original_resolution_count"] == 1
    assert not out.audit["corporate_action_reconciliation"]["requires_cached_share_unit_refresh"]


def test_market_loader_rebuilds_units_after_removing_approved_third_party_action(tmp_path):
    root, qlib, dates = fixture(tmp_path)
    path = root / "normalized/corporate_actions/data.parquet"
    local = pd.read_parquet(path)
    local.loc[local.action_type.eq("cash_dividend"), "cash_per_share"] = 0.
    local.to_parquet(path, index=False)
    _, review = third_party_fixture(with_action=True)
    entry = review["third_party_capitalizations"][0]
    raw = entry["approved_raw_signatures"][0]
    raw.update(ex_date=dates[125].strftime("%Y%m%d"), record_date=dates[124].strftime("%Y%m%d"),
               stk_div=1., stk_co_rate=1., div_listdate=dates[126].strftime("%Y%m%d"))
    pub, day = str(dates[123].date()), str(dates[125].date())
    entry.update(vendor_event_date=day, source_publication_date=pub,
                 source_ref=f"https://static.cninfo.com.cn/finalpage/{pub}/123.PDF")
    entry["approved_effective_action"].update(ex_date=day, share_multiplier=2.)
    report = normalized_dividend_report(ex_date=day, record_date=str(dates[124].date()),
        cash_dividend_per_pre_action_share=None, cash_available_date=None, share_multiplier="2",
        stock_bonus_rate="0", capital_conversion_rate="1", raw=raw,
        exclusion_reasons=["missing-gross-cash-dividend"])
    out = module().load_market_inputs(root, qlib_root=qlib, start=dates[120], end=dates[126],
                                      dividend_report=report, original_action_review=review)
    audit = out.audit["corporate_action_reconciliation"]
    assert out.corporate_actions.empty and audit["unresolved_candidates"] == []
    assert audit["third_party_capitalization_resolution_count"] == 1
    assert not audit["requires_cached_share_unit_refresh"] and audit["share_unit_refresh_applied"]
    assert out.bars.volume.eq(200_000.).all()


def test_share_multiplier_crosscheck_only_needs_lightweight_local_actions(tmp_path, monkeypatch):
    root, _, dates = fixture(tmp_path)
    mod = module()
    monkeypatch.setattr(mod, "_raw_prices", lambda *a, **kw: pytest.fail("must not load prices"))
    crosscheck = mod.local_action_share_multipliers(root, symbols=[SYMBOL], end=dates[126])
    assert crosscheck == {("600001.SH", str(dates[125].date())): 2.}
