import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest


STUDY = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("jlaw_related", STUDY / "run_related.py")
module = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = module
spec.loader.exec_module(module)


def test_paper_scores_use_calendar_windows_and_no_skip():
    dates = pd.bdate_range("2019-01-01", "2020-03-31")
    close = pd.DataFrame({"A": np.arange(len(dates)) + 100.0}, index=dates)
    close.loc["2019-02-01", "A"] = 10000
    observation = pd.Timestamp("2020-03-31")
    high, momentum = module.paper_scores(close, observation)
    assert high.A == pytest.approx(1.0)
    previous = close.loc[:(observation.to_period("M")-6).end_time.normalize()].iloc[-1].A
    assert momentum.A == pytest.approx(close.iloc[-1].A / previous - 1)
    close.loc["2020-03-31", "A"] *= 1.1
    assert module.paper_scores(close, observation)[1].A > momentum.A


def test_rank_fraction_has_stable_ties_and_no_future_dependence():
    scores = pd.Series([1, 1, 3, np.nan], index=["B", "A", "C", "D"])
    assert module.select_top(scores, pd.Series(True, index=scores.index), .5) == ["C", "A"]
    dates = pd.bdate_range("2019-01-01", periods=400)
    frame = pd.DataFrame({"A": np.linspace(10, 20, 400)}, index=dates)
    expected = module.paper_scores(frame.iloc[:300], dates[299])
    frame.iloc[300:] *= 1000
    actual = module.paper_scores(frame, dates[299])
    for left, right in zip(expected, actual):
        pd.testing.assert_series_equal(left, right)


def test_six_cohorts_aggregate_and_expire_without_renormalizing_warmup():
    cohorts = [["A", "B"]]
    assert module.cohort_weights(cohorts) == {"A": pytest.approx(.95/12), "B": pytest.approx(.95/12)}
    cohorts = [["A"]] * 5 + [["B"]]
    assert sum(module.cohort_weights(cohorts).values()) == pytest.approx(.95)
    cohorts.append(["C"])
    weights = module.cohort_weights(cohorts)
    assert weights["A"] == pytest.approx(.95 * 4 / 6)
    assert weights["C"] == pytest.approx(.95 / 6)


def test_clenow_regression_and_pre_filter_rank_order():
    close = pd.Series(10 * np.exp(np.arange(220) * .001))
    f = module.clenow_features(close, close * 1.005, close * .995)
    assert f.score.iloc[-1] == pytest.approx(np.exp(.25)-1, rel=1e-8)
    assert bool(f.good.iloc[-1])
    scores = pd.Series([3, 2, 1], index=["A", "B", "C"])
    good = pd.Series([False, True, True], index=scores.index)
    pool = module.clenow_pool(scores, good, pd.Series(True, index=scores.index), count=2)
    assert pool == ["B"]  # 先取前2，再good_stock；不能补进C。


def test_clenow_two_day_gap_and_future_prefix():
    close = pd.Series(np.linspace(10, 12, 220))
    high, low = close * 1.01, close * .99
    high.iloc[-3] = 8
    f = module.clenow_features(close, high, low)
    assert not bool(f.good.iloc[-1])
    expected = module.clenow_features(close.iloc[:200], high.iloc[:200], low.iloc[:200])
    close.iloc[200:] *= 100
    pd.testing.assert_frame_equal(module.clenow_features(close, high, low).iloc[:200], expected)


def test_historical_membership_does_not_backfill_future_constituents():
    intervals = pd.DataFrame({"symbol": ["A", "B"],
        "start_date": pd.to_datetime(["2019-01-01", "2021-01-01"]),
        "end_date": pd.to_datetime(["2020-12-31", "2022-12-31"])})
    assert module.members_on(intervals, pd.Timestamp("2020-01-02")) == {"A"}


def test_missing_atr_does_not_create_risk_position():
    assert module.clenow_target(1e7, 10, np.nan) == 0
    assert module.clenow_target(1e7, 10, 0) == 0
    assert module.clenow_target(1e7, 10, .5) == pytest.approx(200000)


def test_weekly_third_session_short_week_clamps_to_last():
    dates = pd.to_datetime(["2024-02-05", "2024-02-06", "2024-02-07", "2024-02-08",
                            "2024-02-19", "2024-02-20"])
    assert module.weekly_execution_days(dates) == {pd.Timestamp("2024-02-07"),
                                                  pd.Timestamp("2024-02-20")}


def test_paused_bar_is_skipped_and_features_only_forward_fill():
    close = np.linspace(10, 20, 220)
    p = pd.DataFrame({"close": close, "adj_close": close, "high": close*1.01, "low": close*.99})
    expected = module.clenow_trading_features(p, np.zeros(len(p), dtype=bool))
    p = pd.concat([p.iloc[:200], pd.DataFrame({"close":[999], "adj_close":[999], "high":[1000], "low":[998]}), p.iloc[200:]], ignore_index=True)
    paused = np.zeros(len(p), dtype=bool)
    paused[200] = True
    actual = module.clenow_trading_features(p, paused)
    pd.testing.assert_series_equal(actual.iloc[200], actual.iloc[199], check_names=False)
    pd.testing.assert_frame_equal(actual.drop(index=200).reset_index(drop=True), expected)


def test_uniform_adjustment_scale_keeps_clenow_score_and_risk_weight():
    close = np.linspace(10, 20, 220)
    p = pd.DataFrame({"close": close, "adj_close": close, "high": close*1.01, "low": close*.99})
    expected = module.clenow_trading_features(p, np.zeros(len(p), dtype=bool))
    p.adj_close *= 7
    actual = module.clenow_trading_features(p, np.zeros(len(p), dtype=bool))
    assert actual.iloc[-1].score == pytest.approx(expected.iloc[-1].score, rel=1e-7)
    assert actual.iloc[-1].good == expected.iloc[-1].good
    assert module.clenow_target(1e7, 140, actual.iloc[-1].atr) == pytest.approx(module.clenow_target(1e7, 20, expected.iloc[-1].atr))


def test_book_initial_capital_matches_frozen_config_and_cash_ledger():
    market = type("EmptyMarket", (), {"actions": None})()
    book = module.Book(market, 1, 10_000_000)
    assert book.config.initial_cash == book.cash == 10_000_000
    assert book.cash_records[0]["amount"] == book.cash_records[0]["cash_after"] == 10_000_000


@pytest.mark.parametrize("observation,anchor", [("2020-02-28","2019-08-30"),
                                               ("2020-08-31","2020-02-28"),
                                               ("2019-02-28","2018-08-31")])
def test_six_month_momentum_anchors_month_end_including_leap_year(observation, anchor):
    dates = pd.bdate_range("2018-01-01", "2020-08-31")
    close = pd.DataFrame({"A": np.arange(len(dates)) + 100.0}, index=dates)
    _, score = module.paper_scores(close, observation)
    assert score.A == pytest.approx(close.loc[observation,"A"] / close.loc[anchor,"A"] - 1)


def merger_market(ratio=2, available="2024-01-04", no_limit=False):
    dates = pd.bdate_range("2024-01-02", "2024-01-05")
    shape = (len(dates), 2)
    class Market:
        actions = None
        symbol_index = {"OLD": 0, "NEW": 1}
        day_index = {d: i for i,d in enumerate(dates)}
        merger_events = [{"old_symbol":"OLD", "new_symbol":"NEW", "ratio":ratio,
            "rights_date":"2024-01-02", "tradable_date":available,
            "no_price_limit_on_first_day":no_limit, "source_urls":["test-fixture"]}]
        arrays = {"open":np.tile([20.,10.], (len(dates),1)),
                  "close":np.tile([20.,10.], (len(dates),1)), "volume":np.full(shape,1e9),
                  "high_limit":np.full(shape,1e6), "low_limit":np.zeros(shape),
                  "paused":np.zeros(shape,dtype=bool), "is_st":np.zeros(shape,dtype=bool),
                  "state_known":np.ones(shape,dtype=bool)}
        def point(self, day, symbol):
            return self.day_index[pd.Timestamp(day)],self.symbol_index[symbol]
    return Market()


def test_exchange_preserves_cost_cash_and_does_not_unlock_old_receivable_daily():
    market = merger_market()
    book = module.Book(market, 1, 10000)
    book.positions["OLD"] = module.Position("OLD",100,20,20,available_shares=100)
    book.positions["NEW"] = module.Position("NEW",100,10,10,available_shares=100)
    for day in pd.to_datetime(["2024-01-02","2024-01-03"]):
        book.mark_close(day)
        book.order_target(day,"OLD",0,"open")
        assert book.orders.iloc[-1].reason == "paused"
        assert book.positions["OLD"].shares == 100
    book.mark_close("2024-01-04")
    assert "OLD" not in book.positions
    assert book.positions["NEW"].shares == 300
    assert book.positions["NEW"].average_cost * 300 == pytest.approx(3000)
    assert book.cash == 10000
    assert book.equity.iloc[-1].total_value == pytest.approx(13000)
    book.order_target("2024-01-04","NEW",400,"open")
    book.order_target("2024-01-04","NEW",0,"open")
    assert book.positions["NEW"].shares == 100  # 同日新买仍受T+1，不能被事件重置解锁。
    assert len(book.corporate_actions) == 1


def test_public_unlimited_listing_date_override_and_conservative_fraction_floor():
    market = merger_market(ratio=1.6008,available="2024-01-02",no_limit=True)
    market.arrays["state_known"][0,1] = False
    market.arrays["high_limit"][0,1] = np.nan
    market.arrays["low_limit"][0,1] = np.nan
    book = module.Book(market,1,10000)
    book.positions["OLD"] = module.Position("OLD",8200,20,20,available_shares=8200)
    book._start_session("2024-01-02")
    assert book.positions["NEW"].shares == 13126
    event = book.corporate_actions.iloc[-1]
    assert 0 <= event.discarded_fractional_shares < 1
    assert event.discarded_fractional_shares == pytest.approx(.56)
    assert book.positions["NEW"].average_cost * 13126 == pytest.approx(164000)
    assert book._state("2024-01-02","NEW")["limit_quality"] == "A"
    book.order_target("2024-01-02","NEW",0,"open")
    assert "NEW" not in book.positions
    # 事实覆盖只限公开事件的确切新股/日期，其余未知状态仍保留C级。
    market.arrays["state_known"][1,1] = False
    assert book._state("2024-01-03","NEW")["status_quality"] == "C"


def test_related_export_updates_same_result_and_uses_public_event_references(tmp_path, monkeypatch):
    protocol = {"study": "complete-trend", "sources": {"community": "https://example.org/strategy"},
                "capital": {"initial_cash": 10000000}, "execution": {},
                "scenarios": [{"id": "clenow-community"}],
                "source_event_files": [
                    {"path": str(module.ROOT / "data/public-announcement.pdf"),
                     "source_url": "https://example.org/public-announcement.pdf"},
                    {"path": "/Users/private-user/cache/announcement.pdf",
                     "source_url": "https://example.org/another-announcement.pdf"}]}
    (tmp_path / "protocol.json").write_text(json.dumps(protocol))
    output = tmp_path / "result"
    output.mkdir()
    (output / "report.md").write_text("report")
    market = SimpleNamespace(calendar=pd.to_datetime(["2015-01-05", "2026-10-23"]),
                             index=[1., 2.], index_good=[False, True], identity_audit=[],
                             input_rows=2, symbols=["SH600001"])
    values = iter([.15, .17])
    store = SimpleNamespace(read_manifest=lambda name: {"provider": "public", "row_count": 2,
        "source_files": [{"path": "/Users/private-user/cache/data"}]})
    market.store = store
    monkeypatch.setattr(module, "STUDY", tmp_path)
    monkeypatch.setattr(module, "ResearchDataStore", lambda: store)
    monkeypatch.setattr(module, "RelatedMarket", lambda store: market)
    monkeypatch.setattr(module, "simulate", lambda *args: (object(), None, None, None))
    monkeypatch.setattr(module, "export_book", lambda *args: None)
    monkeypatch.setattr(module, "summarize", lambda *args: {"total_return": next(values)})
    monkeypatch.setattr(module.socket.socket, "connect", module.socket.socket.connect)
    monkeypatch.setattr(sys, "argv", [str(STUDY / "run_related.py"), "--output", str(output)])
    module.main()
    module.main()
    result = json.loads((output / "manifest.json").read_text())
    assert result["metrics"]["clenow-community"]["total_return"] == .17
    assert (output / "report.md").read_text() == "report"
    serialized = json.dumps(result)
    assert "private-user" not in serialized and str(module.ROOT) not in serialized
    assert str(tmp_path) not in serialized
    events = json.loads((output / "raw/share_exchange_sources.json").read_text())
    assert events[0]["path"] == "data/public-announcement.pdf"
    assert "path" not in events[1]
    assert not {"source.py", "support.py", "engine.py", "protocol.json", "input_manifest.json"} & {
        item.name for item in output.iterdir()}
