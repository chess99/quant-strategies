import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest


PATH = Path(__file__).resolve().parents[1] / "h2_run.py"


@pytest.fixture
def runner():
    spec = importlib.util.spec_from_file_location("personal_h2_runner_test", PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def dataset(tmp_path):
    dates = pd.DatetimeIndex(pd.to_datetime([
        "2013-12-30", "2013-12-31", "2014-01-02", "2014-01-03", "2026-11-12"]))
    protocol = json.loads((PATH.parent / "h2-protocol.json").read_text())
    symbols = protocol["pool"] + [protocol["extra_benchmark_symbol"]]
    audit = {"confirmation_ready": True, "start": "2012-01-01", "end": "2026-11-12",
             "frozen_pool": protocol["pool"], "created_utc": "2026-11-14T00:00:00Z",
             "assets": [{"symbol": symbol, "confirmation_ready": True} for symbol in symbols]}
    (tmp_path / "audit.json").write_text(json.dumps(audit))
    pd.DataFrame({"trade_date": dates}).to_csv(tmp_path / "calendar.csv", index=False)
    for symbol in symbols:
        directory = tmp_path / symbol
        directory.mkdir()
        pd.DataFrame({"symbol": symbol, "trade_date": dates, "open": 10., "close": 10.,
                      "volume": 100_000., "price_kind": "raw-executable",
                      "volume_unit": "fund-shares"}).to_csv(directory / "raw-bars.csv", index=False)
        pd.DataFrame(columns=["symbol", "action_date", "pay_date", "cash_per_share",
                              "share_multiplier", "source_url"]).to_csv(directory / "actions.csv", index=False)
        (directory / "signal-bars.csv").write_text("DO NOT READ QFQ SIGNALS")
    return tmp_path, dates, symbols


def fake_account(bars, calendar, schedule, actions, **kwargs):
    dates = pd.DatetimeIndex(calendar)
    values = np.linspace(kwargs["initial_cash"], kwargs["initial_cash"] * 1.01, len(dates))
    returns = np.r_[0., values[1:] / values[:-1] - 1.]
    equity = pd.DataFrame({"trade_date": dates, "total_value": values, "daily_return": returns,
                           "cash": values, "positions_value": 0., "receivables": 0., "cash_ratio": 1.})
    return {"equity": equity,
            "trades": pd.DataFrame(columns=["trade_date", "symbol", "filled_shares", "gross_value", "commission"]),
            "orders": pd.DataFrame(columns=["trade_date", "symbol", "reason"]),
            "cash": pd.DataFrame(columns=["trade_date", "symbol", "event", "amount"]),
            "holdings": pd.DataFrame(columns=["trade_date", "symbol", "market_value"]),
            "actions": pd.DataFrame(), "receivables": pd.DataFrame(), "plans": pd.DataFrame(),
            "metrics": {"annualized_return": np.nan}}


def patch_pipeline(runner, monkeypatch):
    monkeypatch.setattr(runner.MODEL, "total_return_index", lambda bars, actions: bars.pivot(
        index="trade_date", columns="symbol", values="close"))
    monkeypatch.setattr(runner.MODEL, "conservative_execution_bars", lambda bars, actions: bars)
    monkeypatch.setattr(runner.MODEL, "build_schedule", lambda *args, **kwargs: [])
    monkeypatch.setattr(runner.ACCOUNT, "run_account", fake_account)
    monkeypatch.setitem(runner.PROTOCOL["planned_diagnostics"]["paired_bootstrap"], "replications", 5)


def test_registry_is_fixed_complete_and_reuses_primary_neighbor_point(runner):
    cases = runner.case_registry()
    assert len(cases) == 36
    assert len({case["case_id"] for case in cases}) == 36
    counts = pd.Series(case["kind"] for case in cases).value_counts().to_dict()
    assert counts == {"base": 4, "doublecost": 4, "delay": 4, "capital": 8, "neighbor": 16}
    assert not any(case["kind"] == "neighbor" and case["momentum_days"] == 34
                   and case["top_k"] == 3 for case in cases)
    assert {case["initial_cash"] for case in cases if case["kind"] == "capital"} == {200_000, 2_000_000}


def test_input_gate_runs_before_any_price_or_calendar_read(runner, tmp_path, monkeypatch):
    (tmp_path / "audit.json").write_text('{"confirmation_ready": false}')
    monkeypatch.setattr(pd, "read_csv", lambda *args, **kwargs: pytest.fail("unapproved input read"))
    with pytest.raises(ValueError, match="confirmation"):
        runner.load_inputs(tmp_path)


def test_input_loader_uses_raw_and_explicit_actions_and_never_qfq(runner, dataset):
    root, dates, symbols = dataset
    action_file = root / symbols[0] / "actions.csv"
    pd.DataFrame([{"symbol": symbols[0], "action_date": dates[3], "pay_date": dates[-1],
                   "cash_per_share": .1, "share_multiplier": 1., "source_url": "https://official.test/div"}]).to_csv(action_file, index=False)
    data = runner.load_inputs(root)
    assert len(data["bars"]) == len(dates) * 14
    assert data["actions"].iloc[0].ex_date == dates[3]
    assert data["actions"].iloc[0].source_ref == "https://official.test/div"


def test_missing_fixed_asset_or_wrong_price_kind_blocks_input(runner, dataset):
    root, _, symbols = dataset
    path = root / symbols[0] / "raw-bars.csv"
    frame = pd.read_csv(path)
    frame["price_kind"] = "qfq-signal-only"
    frame.to_csv(path, index=False)
    with pytest.raises(ValueError, match="raw"):
        runner.load_inputs(root)
    path.unlink()
    with pytest.raises(ValueError):
        runner.load_inputs(root)


@pytest.mark.parametrize("field", ["price_kind", "volume_unit"])
def test_missing_price_or_share_basis_cannot_reuse_a_prior_ready_audit(runner, dataset, field):
    root, _, symbols = dataset
    path = root / symbols[0] / "raw-bars.csv"
    pd.read_csv(path).drop(columns=[field]).to_csv(path, index=False)
    with pytest.raises(ValueError, match="raw"):
        runner.load_inputs(root)


def test_post_trade_audit_is_separate_and_rejects_missing_or_excess_real_volume(runner):
    date = pd.Timestamp("2024-01-02")
    bars = pd.DataFrame({"trade_date": [date], "symbol": ["A"], "open": [10.], "volume": [0.]})
    trades = pd.DataFrame({"trade_date": [date], "symbol": ["A"], "filled_shares": [100]})
    assert not runner.post_trade_audit(trades, bars)["valid"]
    bars["volume"] = 50.
    assert not runner.post_trade_audit(trades, bars)["valid"]
    bars["volume"] = 100.
    assert runner.post_trade_audit(trades, bars)["valid"]
    bars["open"] = np.nan
    assert not runner.post_trade_audit(trades, bars)["valid"]


def test_paired_bootstrap_preserves_pairing_and_reports_cagr_difference(runner):
    dates = pd.bdate_range("2020-01-01", periods=150)
    a = pd.Series(np.sin(np.arange(150)) * .001 + .0002, index=dates)
    out = runner.paired_bootstrap(a, a.copy(), block_sessions=63, replications=40, seed=7)
    assert out["annualized_difference"] == pytest.approx(0.)
    assert out["ci95"] == pytest.approx([0., 0.])
    assert out == runner.paired_bootstrap(a, a.copy(), block_sessions=63, replications=40, seed=7)


def test_half_side_turnover_uses_daily_nav_and_metrics_use_250_sessions(runner):
    dates = pd.bdate_range("2024-01-02", periods=2)
    equity = pd.DataFrame({"trade_date": dates, "total_value": [100., 200.],
                           "daily_return": [0., 1.], "cash_ratio": [0., 0.]})
    trades = pd.DataFrame({"trade_date": dates, "gross_value": [20., 20.]})
    stats = runner.summarize_account({"equity": equity, "trades": trades})
    assert stats["annualized_half_side_turnover"] == pytest.approx((.1 + .05) * 250 / 2)
    assert stats["annualized_return"] == pytest.approx(2. ** 125 - 1)
    assert stats["worst_750_session_return"] is None


def test_contribution_reconciles_dividend_receivable_and_payment_without_double_count(runner):
    dates = pd.to_datetime(["2024-01-02", "2024-01-03", "2024-01-04"])
    out = {"equity": pd.DataFrame({"trade_date": dates, "total_value": [100., 100., 100.],
                                   "daily_return": [0., 0., 0.]}),
           "holdings": pd.DataFrame({"trade_date": dates, "symbol": ["A"] * 3,
                                     "market_value": [100., 90., 90.]}),
           "cash": pd.DataFrame({"trade_date": dates, "symbol": ["A"] * 3,
                                 "event": ["buy", "none", "dividend_payment"], "amount": [-100., 0., 10.]}),
           "receivables": pd.DataFrame({"symbol": ["A"], "ex_date": [dates[1]],
                                         "paid_date": [dates[2]], "amount": [10.]})}
    attribution = runner.holding_contributions(out)
    assert attribution["reconciliation_max_abs_error"] < 1e-10
    assert attribution["by_asset"][0]["pnl"] == 0.


def test_runner_keeps_warmup_bars_but_only_evaluates_frozen_period(runner, dataset, tmp_path, monkeypatch):
    root, dates, _ = dataset
    patch_pipeline(runner, monkeypatch)
    calls = []
    def capture(bars, calendar, schedule, actions, **kwargs):
        calls.append((bars.trade_date.min(), pd.DatetimeIndex(calendar), kwargs))
        return fake_account(bars, calendar, schedule, actions, **kwargs)
    monkeypatch.setattr(runner.ACCOUNT, "run_account", capture)
    out = runner.run_study(root, output=tmp_path / "results")
    assert out["status"] == "completed"
    assert len(calls) == 36
    assert all(first == dates[0] for first, _, _ in calls)
    assert all(calendar.min() == dates[2] and calendar.max() == dates[-1]
               for _, calendar, _ in calls)
    assert sum(kwargs["commission"] == .0006 for _, _, kwargs in calls) == 4
    manifest = json.loads((tmp_path / "results/manifest.json").read_text())
    assert manifest["source"]["kind"] == "local-reference"
    assert "strategies/joinquant/multi-asset-etf-momentum-epo/baseline.py" in manifest["source"]["files"]
    assert not any(Path(path).is_absolute() for path in manifest["source"]["files"])
    assert "NaN" not in (tmp_path / "results/analysis.json").read_text()
    assert len(list((tmp_path / "results/raw").glob("*/equity.csv"))) == 4


def test_invalid_post_trade_evidence_publishes_reason_without_curves(runner, dataset, tmp_path, monkeypatch):
    root, _, _ = dataset
    patch_pipeline(runner, monkeypatch)
    def invalid(bars, calendar, schedule, actions, **kwargs):
        out = fake_account(bars, calendar, schedule, actions, **kwargs)
        out["trades"] = pd.DataFrame({"trade_date": [pd.Timestamp(calendar[0])],
                                      "symbol": [runner.SYMBOLS[0]], "filled_shares": [200_000],
                                      "gross_value": [2_000_000.], "commission": [5.]})
        return out
    monkeypatch.setattr(runner.ACCOUNT, "run_account", invalid)
    output = tmp_path / "bad-results"
    result = runner.run_study(root, output=output)
    assert result["status"] == "blocked"
    assert (output / "failure.json").is_file()
    assert not list(output.rglob("equity.csv"))
    assert not (output / "manifest.json").exists()


def test_json_cleaner_converts_nonfinite_numpy_values(runner):
    assert runner.clean_json({"a": np.float64(np.nan), "b": np.float64(np.inf),
                              "c": [np.int64(3), np.bool_(True)]}) == {"a": None, "b": None, "c": [3, True]}


def test_real_synthetic_account_attribution_reconciles_trades_split_dividend_across_year(runner):
    dates = pd.bdate_range("2023-11-30", periods=28)
    bars = pd.DataFrame({"symbol": "SH510300", "trade_date": dates, "open": 10.,
                         "close": 10., "volume": 100_000., "buy_blocked": False,
                         "sell_blocked": False})
    bars.loc[bars.trade_date >= dates[21], ["open", "close"]] = 4.5
    actions = pd.DataFrame([dict(symbol="SH510300", ex_date=dates[21], pay_date=dates[23],
                                 cash_per_share=1., share_multiplier=2., source_ref="official/synthetic")])
    plans = [dict(execution_date=dates[20], observation_date=dates[19], weights={"SH510300": .9}),
             dict(execution_date=dates[21], observation_date=dates[20], weights={})]
    account = runner.ACCOUNT.run_account(bars, dates, plans, actions, initial_cash=10_000.)
    result = runner.holding_contributions(account)
    assert result["reconciliation_max_abs_error"] < 1e-8
    assert result["by_asset"][0]["pnl"] == pytest.approx(account["equity"].iloc[-1].total_value - 10_000.)
    annual = {row["year"]: row["pnl"] for row in result["by_asset_year"]}
    assert annual[2024] == pytest.approx(0.)  # Payment is conversion of the existing receivable.
    assert annual[2023] == pytest.approx(result["by_asset"][0]["pnl"])


def test_cash_interest_is_separate_from_security_pnl_reconciliation(runner):
    dates = pd.bdate_range("2024-01-02", periods=2)
    account = {"equity": pd.DataFrame({"trade_date": dates, "total_value": [100., 101.],
                                       "daily_return": [0., .01]}),
               "holdings": pd.DataFrame(), "receivables": pd.DataFrame(),
               "cash": pd.DataFrame({"trade_date": [dates[1]], "symbol": [None],
                                     "event": ["interest"], "amount": [1.]})}
    result = runner.holding_contributions(account)
    assert result["reconciliation_max_abs_error"] == 0.
    assert result["cash_interest_pnl"] == 1.


def test_daily_aggregate_fill_also_must_not_exceed_real_traded_volume(runner):
    date = pd.Timestamp("2024-01-02")
    bars = pd.DataFrame({"trade_date": [date], "symbol": ["A"], "open": [10.], "volume": [100.]})
    trades = pd.DataFrame({"trade_date": [date, date], "symbol": ["A", "A"], "filled_shares": [80, 80]})
    assert not runner.post_trade_audit(trades, bars)["valid"]
