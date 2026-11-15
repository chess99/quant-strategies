"""独立验证器使用手工账本，不调用账户引擎或真实股票收益。"""

import importlib.util
import json
from pathlib import Path
from decimal import Decimal, ROUND_FLOOR

import numpy as np
import pandas as pd
import pytest


SOURCE = Path(__file__).resolve().parents[1] / "h1_validate.py"
DAYS = pd.to_datetime(["2024-01-08", "2024-01-09", "2024-01-10"])
SYMBOL = "SH600000"
PARAMS = dict(initial_cash=2000., commission=.0003, min_commission=5., slippage=0.,
              cash_dividend_tax=.2, stock_bonus_tax=.2)
FULL_TABLES = ("cash", "holdings", "actions", "receivables")


@pytest.fixture
def module():
    spec = importlib.util.spec_from_file_location("h1_independent_validation", SOURCE)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


def ledger(folder, compressed=False):
    folder.mkdir(parents=True)
    nav = np.array([1994.99, 1970.99, 1965.531])
    returns = nav / np.r_[2000., nav[:-1]] - 1
    frames = {
        "equity": pd.DataFrame(dict(trade_date=DAYS, cash=[994.99, 994.99, 1965.531],
            positions_value=[1000., 900., 0.], receivables=[0., 76., 0.], total_value=nav,
            daily_return=returns, cash_ratio=np.array([994.99, 994.99, 1965.531]) / nav)),
        "holdings": pd.DataFrame(dict(trade_date=DAYS[:2], symbol=SYMBOL, shares=[100, 120],
            available_shares=[0, 120], close=[10., 7.5], market_value=[1000., 900.], stale_quote=False)),
        "trades": pd.DataFrame(dict(trade_date=DAYS[[0, 2]], symbol=SYMBOL, side=["buy", "sell"],
            filled_shares=[100, 120], price=[10., 7.5], gross_value=[1000., 900.],
            commission=[5., 5.], stamp_tax=[0., .45], transfer_fee=[.01, .009], total_fee=[5.01, 5.459])),
        "cash": pd.DataFrame(dict(trade_date=[pd.NaT, DAYS[0], DAYS[2], DAYS[2], DAYS[2], DAYS[2]],
            event=["initial_cash", "buy", "dividend_payment", "dividend_tax", "stock_bonus_tax", "sell"],
            symbol=[None, SYMBOL, SYMBOL, SYMBOL, SYMBOL, SYMBOL],
            amount=[2000., -1005.01, 100., -20., -4., 894.541],
            cash_after=[2000., 994.99, 1094.99, 1074.99, 1070.99, 1965.531])),
        "actions": pd.DataFrame([dict(symbol=SYMBOL, trade_date=DAYS[1], ex_date=DAYS[1],
            record_date=DAYS[0], pay_date=DAYS[2], cash_per_share=1., share_multiplier=1.2,
            shares_before=100, shares_after=120, entitled_shares=100, stock_bonus_rate=.2,
            capital_conversion_rate=0., bonus_shares=20., bonus_taxable_amount=20.,
            bonus_tax_amount=4., bonus_tax_pay_date=DAYS[2], share_available_date=DAYS[1],
            receivable_created=76., source_ref="official/synthetic")]),
        "receivables": pd.DataFrame([
            dict(symbol=SYMBOL, ex_date=DAYS[1], record_date=DAYS[0], pay_date=DAYS[2], paid_date=DAYS[2],
                 entitled_shares=100, gross_amount=100., tax_amount=20., amount=80., claim_kind="cash_dividend",
                 source_ref="official/synthetic"),
            dict(symbol=SYMBOL, ex_date=DAYS[1], record_date=DAYS[0], pay_date=DAYS[2], paid_date=DAYS[2],
                 entitled_shares=100, gross_amount=0., tax_amount=4., amount=-4., claim_kind="stock_bonus_tax",
                 bonus_shares=20., taxable_amount=20., bonus_tax_par_value_per_share=1.,
                 bonus_tax_basis_source_ref="official/par-1-CNY", source_ref="official/synthetic")]),
    }
    for name, frame in frames.items():
        frame.to_csv(folder / (name + (".csv.gz" if compressed else ".csv")), index=False)
    metrics = dict(annualized_return=(nav[-1] / 2000.) ** (250 / 3) - 1,
                   maximum_drawdown=1 - nav[-1] / 2000.,
                   sharpe=returns.mean() / returns.std(ddof=1) * np.sqrt(250),
                   longest_underwater_trading_days=3)
    return frames, metrics


def test_complete_manual_ledger_reconciles_nav_cash_taxes_rights_and_metrics(module, tmp_path):
    frames, metrics = ledger(tmp_path / "account")
    audit = module.validate_account(tmp_path / "account", parameters=PARAMS, expected_metrics=metrics, require_full=True)
    assert audit["all_passed"] and audit["scope"] == "full-ledger"
    assert audit["max_account_identity_error_cny"] < 1e-9
    assert audit["max_cash_ledger_error_cny"] < 1e-9
    assert audit["metrics_recomputed"]["annualized_return"] == pytest.approx(metrics["annualized_return"])
    assert audit["metrics_recomputed"]["longest_underwater_trading_days"] == 3
    assert audit["independent_price_check"]["status"] == "unavailable"
    assert audit["fee_totals"]["stamp_tax"] == .45


def test_gzip_and_independent_raw_close_open_are_supported(module, tmp_path):
    frames, metrics = ledger(tmp_path / "account", compressed=True)
    raw = pd.DataFrame(dict(symbol=SYMBOL, trade_date=DAYS, open=[10., 7.5, 7.5], close=[10., 7.5, 7.5]))
    audit = module.validate_account(tmp_path / "account", parameters=PARAMS,
                                    expected_metrics=metrics, raw_bars=raw)
    assert audit["all_passed"] and audit["independent_price_check"]["checked_holding_rows"] == 2
    assert audit["independent_price_check"]["checked_trade_rows"] == 2
    raw.loc[raw.trade_date.eq(DAYS[1]), "close"] = 8.
    assert not module.validate_account(tmp_path / "account", parameters=PARAMS, raw_bars=raw)["all_passed"]


@pytest.mark.parametrize("table,column,row,value,code", [
    ("equity", "total_value", 1, 1990., "account-identity"),
    ("cash", "cash_after", 1, 995., "cash-running-balance"),
    ("trades", "stamp_tax", 1, 0., "transaction-fees"),
    ("trades", "gross_value", 0, 999., "trade-gross"),
    ("holdings", "shares", 1, 130, "share-ledger"),
    ("receivables", "amount", 1, 0., "claim-net-amount"),
    ("receivables", "paid_date", 1, "2024-01-09", "claim-payment-date"),
    ("actions", "entitled_shares", 0, 120, "record-entitlement"),
])
def test_tampering_is_reported_without_writing_replacement_equity(module, tmp_path, table, column, row, value, code):
    folder = tmp_path / "account"
    frames, _ = ledger(folder)
    frames[table].loc[row, column] = value
    frames[table].to_csv(folder / (table + ".csv"), index=False)
    original = (folder / "equity.csv").read_bytes()
    audit = module.validate_account(folder, parameters=PARAMS)
    assert not audit["all_passed"]
    assert code in {issue["code"] for issue in audit["issues"]}
    assert (folder / "equity.csv").read_bytes() == original


def test_missing_claim_cannot_be_hidden_by_consistent_but_wrong_cash_and_nav(module, tmp_path):
    folder = tmp_path / "account"
    frames, _ = ledger(folder)
    frames["receivables"].iloc[:1].to_csv(folder / "receivables.csv", index=False)
    audit = module.validate_account(folder, parameters=PARAMS)
    assert not audit["all_passed"] and "action-claim-coverage" in {r["code"] for r in audit["issues"]}


def test_metrics_only_scope_does_not_claim_cash_holdings_or_source_price_checks(module, tmp_path):
    folder = tmp_path / "account"
    _, metrics = ledger(folder)
    for name in ("cash", "holdings", "actions", "receivables"):
        (folder / (name + ".csv")).unlink()
    audit = module.validate_account(folder, parameters=PARAMS, expected_metrics=metrics)
    assert audit["all_passed"] and audit["scope"] == "metrics-only"
    assert "cash-ledger" in audit["not_checked"] and "share-ledger" in audit["not_checked"]
    assert not module.validate_account(folder, parameters=PARAMS, require_full=True)["all_passed"]


def test_result_registry_resolves_aliases_requires_main_full_and_outputs_only_audit(module, tmp_path):
    root = tmp_path / "result"
    _, metrics = ledger(root / "raw" / "main")
    frames, _ = ledger(root / "raw" / "control")
    for name in ("cash", "holdings", "actions", "receivables"):
        (root / "raw" / "control" / (name + ".csv")).unlink()
    cases = [dict(PARAMS, case_id="base__primary", account_id="main", role="primary", spec="base"),
             dict(PARAMS, case_id="base__control__1", account_id="control", role="control", spec="base"),
             dict(PARAMS, case_id="age40__primary", account_id="main", role="primary", spec="age40")]
    (root / "registry.json").write_text(json.dumps(cases))
    (root / "analysis.json").write_text(json.dumps({"cases": [dict(case, **metrics) for case in cases]}))
    target = tmp_path / "audit.json"
    result = module.validate_result(root, output=target)
    assert result["all_passed"] and len(result["accounts"]) == 2
    assert result["case_labels"] == 3 and result["full_account_ids"] == ["main"]
    assert json.loads(target.read_text())["all_passed"]
    assert sorted(p.name for p in tmp_path.iterdir()) == ["audit.json", "result"]
    original = (root / "registry.json").read_bytes()
    with pytest.raises(ValueError, match="audit output"):
        module.validate_result(root, output=root / "registry.json")
    assert (root / "registry.json").read_bytes() == original


def test_expected_metric_disagreement_and_duplicate_equity_dates_fail(module, tmp_path):
    folder = tmp_path / "account"
    frames, metrics = ledger(folder)
    metrics["sharpe"] += 1
    assert not module.validate_account(folder, parameters=PARAMS, expected_metrics=metrics)["all_passed"]
    pd.concat([frames["equity"], frames["equity"].iloc[:1]]).to_csv(folder / "equity.csv", index=False)
    result = module.validate_account(folder, parameters=PARAMS)
    assert not result["all_passed"] and "input-contract" in {i["code"] for i in result["issues"]}


def test_manifest_declared_control_requires_its_full_book_and_reports_both_accounts(module, tmp_path):
    root = tmp_path / "result"
    _, metrics = ledger(root / "raw" / "main")
    control_frames, _ = ledger(root / "raw" / "control")
    cases = [dict(PARAMS, case_id="base__primary", account_id="main"),
             dict(PARAMS, case_id="base__control__20261114", account_id="control")]
    (root / "registry.json").write_text(json.dumps(cases))
    (root / "analysis.json").write_text(json.dumps({"cases": [dict(case, **metrics) for case in cases]}))
    (root / "manifest.json").write_text(json.dumps({"full_account_ids": ["main", "control"]}))
    result = module.validate_result(root)
    assert result["all_passed"] and result["full_account_ids"] == ["main", "control"]
    (root / "raw" / "control" / "holdings.csv").unlink()
    result = module.validate_result(root)
    assert not result["all_passed"]
    control = next(row for row in result["accounts"] if row["account_id"] == "control")
    assert "required-full-ledger" in {r["code"] for r in control["issues"]}
    (root / "manifest.json").write_text(json.dumps({"full_account_ids": ["main"]}))
    assert module.validate_result(root)["all_passed"]  # 旧清单仅主账户的档案仍可核验。
    control_frames["holdings"].to_csv(root / "raw" / "control" / "holdings.csv", index=False)


@pytest.mark.parametrize("declared", [["control"], ["main", "unknown"], ["main", "main"], "main"])
def test_manifest_full_account_declarations_cannot_omit_main_or_name_unknown_accounts(module, tmp_path, declared):
    root = tmp_path / "result"
    _, metrics = ledger(root / "raw" / "main")
    case = dict(PARAMS, case_id="base__primary", account_id="main")
    (root / "registry.json").write_text(json.dumps([case]))
    (root / "analysis.json").write_text(json.dumps({"cases": [dict(case, **metrics)]}))
    (root / "manifest.json").write_text(json.dumps({"full_account_ids": declared}))
    result = module.validate_result(root)
    assert not result["all_passed"]
    assert "manifest-full-account-ids" in {r["code"] for r in result["issues"]}


def test_claim_dates_and_bonus_share_count_are_checked_against_registered_action(module, tmp_path):
    folder = tmp_path / "account"
    frames, _ = ledger(folder)
    frames["receivables"].loc[1, "bonus_shares"] = 10.
    frames["receivables"].loc[1, "tax_amount"] = 2.
    frames["receivables"].loc[1, "amount"] = -2.
    frames["receivables"].loc[0, "pay_date"] = pd.NaT
    frames["receivables"].to_csv(folder / "receivables.csv", index=False)
    audit = module.validate_account(folder, parameters=PARAMS)
    reasons = {r["code"] for r in audit["issues"]}
    assert "claim-action-terms" in reasons and "bonus-share-entitlement" in reasons


def test_nonfinite_tampering_still_produces_a_serializable_failure_audit(module, tmp_path):
    folder = tmp_path / "account"
    frames, _ = ledger(folder)
    frames["trades"].loc[0, "total_fee"] = np.nan
    frames["trades"].to_csv(folder / "trades.csv", index=False)
    audit = module.validate_account(folder, parameters=PARAMS)
    assert not audit["all_passed"]
    json.dumps(audit, allow_nan=False)


def test_cash_only_account_with_empty_trade_and_entitlement_tables_is_valid(module, tmp_path):
    folder = tmp_path / "account"
    frames, _ = ledger(folder)
    for name in ("trades", "holdings", "receivables", "actions"):
        frames[name].iloc[:0].to_csv(folder / (name + ".csv"), index=False)
    frames["cash"].iloc[:1].to_csv(folder / "cash.csv", index=False)
    frames["equity"].assign(cash=2000., positions_value=0., receivables=0.,
                            total_value=2000., daily_return=0., cash_ratio=1.).to_csv(folder / "equity.csv", index=False)
    audit = module.validate_account(folder, parameters=PARAMS, require_full=True,
        expected_metrics=dict(annualized_return=0., sharpe=None, maximum_drawdown=0., longest_underwater_trading_days=0))
    assert audit["all_passed"] and audit["metrics_recomputed"]["sharpe"] is None


def etf_ledger(folder):
    frames, _ = ledger(folder)
    frames["trades"] = frames["trades"].assign(stamp_tax=0., transfer_fee=0., total_fee=5.)
    frames["cash"] = frames["cash"].iloc[[0, 1, 2, 5]].copy()
    frames["cash"]["amount"] = [2000., -1005., 100., 895.]
    frames["cash"]["cash_after"] = frames["cash"].amount.cumsum()
    frames["receivables"] = frames["receivables"].iloc[:1].drop(columns=["claim_kind", "record_date"])
    frames["receivables"] = frames["receivables"].assign(tax_amount=0., amount=100.)
    frames["actions"] = frames["actions"][["symbol", "trade_date", "ex_date", "pay_date", "cash_per_share",
                                           "share_multiplier", "shares_before", "shares_after", "source_ref"]]
    nav = np.array([1995., 1995., 1990.])
    returns = nav / np.r_[2000., nav[:-1]] - 1
    frames["equity"] = frames["equity"].assign(cash=[995., 995., 1990.], receivables=[0., 100., 0.],
        total_value=nav, daily_return=returns, cash_ratio=np.array([995., 995., 1990.]) / nav)
    for name, frame in frames.items():
        frame.to_csv(folder / (name + ".csv"), index=False)
    metrics = dict(annualized_return=(1990. / 2000.) ** (250 / 3) - 1,
        sharpe=returns.mean() / returns.std(ddof=1) * np.sqrt(250), maximum_drawdown=.005,
        longest_underwater_trading_days=3)
    return frames, metrics


def test_etf_full_ledger_uses_zero_stock_taxes_and_no_bonus_components(module, tmp_path):
    folder = tmp_path / "core"
    _, metrics = etf_ledger(folder)
    audit = module.validate_account(folder, parameters=dict(PARAMS, asset_type="etf", cash_dividend_tax=0., stock_bonus_tax=0.),
        expected_metrics=metrics, require_full=True)
    assert audit["all_passed"] and audit["fee_totals"]["stamp_tax"] == 0.
    assert audit["fee_totals"]["transfer_fee"] == 0.


def test_etf_entitlement_retains_pre_ex_session_rule_even_if_record_field_is_present(module, tmp_path):
    folder = tmp_path / "core"
    frames, _ = etf_ledger(folder)
    # 股票规则会排除这笔登记前的新买；ETF现有模型仍取除息日前持有的100份。
    frames["actions"]["record_date"] = DAYS[0] - pd.Timedelta(days=1)
    frames["actions"].to_csv(folder / "actions.csv", index=False)
    assert module.validate_account(folder, parameters=dict(PARAMS, asset_type="etf", cash_dividend_tax=0., stock_bonus_tax=0.))["all_passed"]


def test_reference_result_layout_and_source_bars_are_separate_from_stock_scope(module, tmp_path):
    root = tmp_path / "references"
    _, metrics = etf_ledger(root / "raw" / "core_40_40_20")
    etf_ledger(root / "raw" / "equity_etf")
    for name in FULL_TABLES:
        (root / "raw" / "equity_etf" / (name + ".csv")).unlink()
    registry = [dict(case_id=name, account_id=name) for name in ("core_40_40_20", "equity_etf")]
    (root / "registry.json").write_text(json.dumps(registry))
    (root / "manifest.json").write_text(json.dumps({"references": {
        row["case_id"]: {"account": PARAMS} for row in registry}}))
    (root / "analysis.json").write_text(json.dumps({"references": {r["case_id"]: metrics for r in registry}}))
    raw = pd.DataFrame(dict(symbol=SYMBOL, trade_date=DAYS, open=[10., 7.5, 7.5], close=[10., 7.5, 7.5]))
    raw.to_csv(root / "raw" / "source-bars.csv.gz", index=False)
    audit = module.validate_reference_study(root)
    assert audit["all_passed"] and audit["full_account_ids"] == ["core_40_40_20"]
    checks = {a["account_id"]: a for a in audit["accounts"]}
    assert checks["core_40_40_20"]["independent_price_check"]["checked_holding_rows"] == 2
    assert checks["equity_etf"]["scope"] == "metrics-only"


def star_metrics_ledger(folder, side, quantity, full_position=0, available=0, with_price=True):
    frames, _ = ledger(folder)
    for name in FULL_TABLES:
        (folder / (name + ".csv")).unlink()
    gross = quantity * 10.
    stamp = gross * .0005 if side == "sell" else 0.
    trade = dict(trade_date=DAYS[0], symbol="SH688001", side=side, filled_shares=quantity,
        price=10., gross_value=gross, commission=5., stamp_tax=stamp, transfer_fee=gross * .00001,
        total_fee=5. + stamp + gross * .00001, position_shares_before=full_position,
        available_shares_before=available)
    if not with_price:
        trade.pop("price")
    pd.DataFrame([trade]).to_csv(folder / "trades.csv", index=False)


@pytest.mark.parametrize("side,quantity,position,available,valid", [
    ("buy", 100, 0, 0, False), ("buy", 200, 0, 0, True),
    ("sell", 100, 300, 100, False), ("sell", 150, 150, 100, False),
    ("sell", 150, 150, 150, True), ("sell", 100, 100, 100, True),
    ("sell", 200, 300, 200, True),
])
def test_independent_star_minimum_and_complete_small_exit(module, tmp_path, side, quantity, position, available, valid):
    folder = tmp_path / "account"
    star_metrics_ledger(folder, side, quantity, position, available)
    audit = module.validate_account(folder, parameters=PARAMS)
    assert audit["all_passed"] is valid
    if not valid:
        assert any(issue["code"].startswith("star-") for issue in audit["issues"])


def test_star_quantity_audit_does_not_invent_a_price_when_field_is_missing(module, tmp_path):
    folder = tmp_path / "account"
    star_metrics_ledger(folder, "buy", 200, with_price=False)
    audit = module.validate_account(folder, parameters=PARAMS)
    assert not audit["all_passed"] and audit["checks"]["star-buy-minimum"] is True
    assert not any(issue["code"] == "star-buy-minimum" for issue in audit["issues"])
    assert any(issue["code"] == "input-contract" for issue in audit["issues"])


def test_small_star_sale_without_position_metadata_is_unverified_not_assumed_full(module, tmp_path):
    folder = tmp_path / "account"
    star_metrics_ledger(folder, "sell", 100, 100, 100)
    frame = pd.read_csv(folder / "trades.csv").drop(columns=["position_shares_before", "available_shares_before"])
    frame.to_csv(folder / "trades.csv", index=False)
    audit = module.validate_account(folder, parameters=PARAMS)
    assert not audit["all_passed"]
    assert "star-small-exit-unverified" in {r["code"] for r in audit["issues"]}


def test_full_ledger_checks_trade_position_metadata_and_bonus_lock_independently(module, tmp_path):
    folder = tmp_path / "account"
    frames, _ = ledger(folder)
    frames["trades"]["position_shares_before"] = [0, 120]
    frames["trades"]["available_shares_before"] = [0, 120]
    frames["trades"].to_csv(folder / "trades.csv", index=False)
    assert module.validate_account(folder, parameters=PARAMS)["all_passed"]
    frames["trades"].loc[1, "position_shares_before"] = 100
    frames["trades"].to_csv(folder / "trades.csv", index=False)
    audit = module.validate_account(folder, parameters=PARAMS)
    assert "trade-position-context" in {r["code"] for r in audit["issues"]}
    frames["trades"].loc[1, "position_shares_before"] = 120
    frames["trades"].to_csv(folder / "trades.csv", index=False)
    frames["actions"]["share_available_date"] = DAYS[-1] + pd.offsets.BDay()
    frames["actions"].to_csv(folder / "actions.csv", index=False)
    audit = module.validate_account(folder, parameters=PARAMS)
    assert "sell-available-shares" in {r["code"] for r in audit["issues"]}


def exchange_ledger(folder, ratio="1.25", existing_new=False, sell_new=False):
    frames, _ = ledger(folder)
    new = "SZ000001"
    exact = Decimal(120) * Decimal(ratio)
    issued = int(exact.to_integral_value(rounding=ROUND_FLOOR))
    fraction = exact - issued
    frames["trades"] = frames["trades"].iloc[:1].copy()
    frames["cash"] = frames["cash"].iloc[:5].copy()
    frames["holdings"] = frames["holdings"].copy()
    if existing_new:
        buy = frames["trades"].iloc[0].to_dict()
        buy.update(symbol=new, filled_shares=100, price=6., gross_value=600., transfer_fee=.006, total_fee=5.006)
        frames["trades"] = pd.concat([frames["trades"], pd.DataFrame([buy])], ignore_index=True)
        move = dict(trade_date=DAYS[0], event="buy", symbol=new, amount=-605.006, cash_after=0.)
        frames["cash"] = pd.concat([frames["cash"].iloc[:2], pd.DataFrame([move]), frames["cash"].iloc[2:]], ignore_index=True)
        for day in DAYS[:2]:
            frames["holdings"] = pd.concat([frames["holdings"], pd.DataFrame([dict(symbol=new, trade_date=day,
                shares=100, available_shares=0 if day == DAYS[0] else 100, close=6., market_value=600., stale_quote=False)])], ignore_index=True)
    before = 100 if existing_new else 0
    sold = 100 if sell_new else 0
    if sell_new:
        sale = dict(trade_date=DAYS[2], symbol=new, side="sell", filled_shares=100, price=6., gross_value=600.,
                    commission=5., stamp_tax=.3, transfer_fee=.006, total_fee=5.306)
        frames["trades"] = pd.concat([frames["trades"], pd.DataFrame([sale])], ignore_index=True)
        frames["cash"] = pd.concat([frames["cash"], pd.DataFrame([dict(trade_date=DAYS[2], event="sell", symbol=new,
                                                                     amount=594.694, cash_after=0.)])], ignore_index=True)
    after = before + issued
    if after - sold:
        frames["holdings"] = pd.concat([frames["holdings"], pd.DataFrame([dict(symbol=new, trade_date=DAYS[2],
            shares=after - sold, available_shares=before - sold, close=6., market_value=(after - sold) * 6., stale_quote=False)])], ignore_index=True)
    frames["cash"]["cash_after"] = frames["cash"].amount.cumsum()
    frames["holdings"] = frames["holdings"].sort_values(["trade_date", "symbol"]).reset_index(drop=True)
    lifecycle = pd.DataFrame([dict(conversion_id="manual-exchange", kind="share-exchange", symbol=SYMBOL, new_symbol=new,
        exchange_date=DAYS[2], executed_date=DAYS[2], record_date=DAYS[1], source_publication_date=DAYS[0],
        share_available_date=DAYS[2] + pd.offsets.BDay(), ratio=ratio, old_shares_before=120, old_shares_after=0,
        new_shares_before=before, new_shares_after=after, new_shares_issued=issued,
        uncredited_fractional_shares=float(fraction), uncredited_fractional_shares_decimal=str(fraction),
        fractional_valuation_price=6., uncredited_fractional_value_cny=float(fraction * 6),
        fractional_value_upper_bound_cny=6. if fraction else 0., fractional_policy="floor-whole-shares-conservative",
        source_ref="official/manual-exchange", status="executed", new_shares_bought_after_conversion=0,
        new_shares_sold_after_conversion=sold, new_shares_end_of_day=after-sold)])
    frames["lifecycle"] = lifecycle
    dated = frames["cash"].dropna(subset=["trade_date"]).groupby("trade_date").amount.sum().reindex(DAYS, fill_value=0.)
    cash = 2000. + dated.cumsum().to_numpy()
    marked = frames["holdings"].groupby("trade_date").market_value.sum().reindex(DAYS, fill_value=0.).to_numpy()
    nav = cash + marked + np.array([0., 76., 0.])
    frames["equity"] = frames["equity"].assign(cash=cash, positions_value=marked, total_value=nav,
        daily_return=nav / np.r_[2000., nav[:-1]] - 1, cash_ratio=cash/nav)
    for name, frame in frames.items():
        frame.to_csv(folder / (name + ".csv"), index=False)
    return frames


def test_lifecycle_rebuilds_old_new_shares_locks_and_preserves_old_cash_claim(module, tmp_path):
    folder = tmp_path / "account"
    exchange_ledger(folder)
    audit = module.validate_account(folder, parameters=PARAMS, require_full=True)
    assert audit["all_passed"] and audit["lifecycle_events_checked"] == 1
    assert audit["checks"]["lifecycle-share-conservation"]
    assert audit["checks"]["lifecycle-old-unreleased"]


@pytest.mark.parametrize("field,value,code", [
    ("new_shares_issued", 149, "lifecycle-issued"),
    ("uncredited_fractional_shares", .25, "lifecycle-fraction"),
    ("new_shares_before", 100, "lifecycle-share-conservation"),
    ("old_shares_after", 1, "lifecycle-share-conservation"),
    ("share_available_date", "2024-01-08", "lifecycle-dates"),
])
def test_lifecycle_quantities_are_recomputed_not_trusted(module, tmp_path, field, value, code):
    folder = tmp_path / "account"
    frames = exchange_ledger(folder)
    frames["lifecycle"].loc[0, field] = value
    frames["lifecycle"].to_csv(folder / "lifecycle.csv", index=False)
    audit = module.validate_account(folder, parameters=PARAMS)
    assert not audit["all_passed"] and code in {r["code"] for r in audit["issues"]}


def test_lifecycle_merge_then_normal_sale_is_reconciled_at_end_of_day(module, tmp_path):
    folder = tmp_path / "account"
    exchange_ledger(folder, existing_new=True, sell_new=True)
    audit = module.validate_account(folder, parameters=PARAMS)
    assert audit["all_passed"] and audit["checks"]["lifecycle-closing-shares"]


def test_lifecycle_locked_old_or_locked_new_sale_blocks_independent_audit(module, tmp_path):
    folder = tmp_path / "account"
    frames = exchange_ledger(folder)
    frames["actions"]["share_available_date"] = DAYS[-1] + pd.offsets.BDay()
    frames["actions"].to_csv(folder / "actions.csv", index=False)
    audit = module.validate_account(folder, parameters=PARAMS)
    assert "lifecycle-old-unreleased" in {r["code"] for r in audit["issues"]}
    frames = exchange_ledger(tmp_path / "other", sell_new=True)
    audit = module.validate_account(tmp_path / "other", parameters=PARAMS)
    assert "sell-available-shares" in {r["code"] for r in audit["issues"]}


def test_lifecycle_decimal_floor_and_omitted_receipt_are_detected(module, tmp_path):
    folder = tmp_path / "account"
    exchange_ledger(folder, ratio="0.99999999991666666667")
    assert module.validate_account(folder, parameters=PARAMS)["all_passed"]
    (folder / "lifecycle.csv").unlink()
    audit = module.validate_account(folder, parameters=PARAMS)
    assert not audit["all_passed"] and "share-ledger" in {r["code"] for r in audit["issues"]}


def test_lifecycle_metric_only_scope_does_not_claim_share_exchange_reconstruction(module, tmp_path):
    folder = tmp_path / "account"
    exchange_ledger(folder)
    for name in FULL_TABLES:
        (folder / (name + ".csv")).unlink()
    audit = module.validate_account(folder, parameters=PARAMS)
    assert audit["all_passed"] and audit["scope"] == "metrics-only"
    assert "lifecycle-share-conservation" in audit["not_checked"]


def test_lifecycle_value_uses_independent_new_raw_open_when_available(module, tmp_path):
    folder = tmp_path / "account"
    exchange_ledger(folder)
    raw = pd.DataFrame([dict(symbol=SYMBOL, trade_date=DAYS[0], open=10., close=10.),
                        dict(symbol=SYMBOL, trade_date=DAYS[1], open=7.5, close=7.5),
                        dict(symbol="SZ000001", trade_date=DAYS[2], open=6., close=6.)])
    audit = module.validate_account(folder, parameters=PARAMS, raw_bars=raw)
    assert audit["all_passed"] and audit["independent_price_check"]["checked_lifecycle_rows"] == 1
    raw.loc[raw.symbol.eq("SZ000001"), "open"] = 7.
    audit = module.validate_account(folder, parameters=PARAMS, raw_bars=raw)
    assert "lifecycle-raw-open" in {r["code"] for r in audit["issues"]}


def prelisting_exchange_ledger(folder, existing_new=False):
    frames = exchange_ledger(folder, ratio="1.234", existing_new=existing_new)
    receipt = frames["lifecycle"].iloc[0]
    reference = float(Decimal("7.5") / Decimal("1.234"))
    frames["lifecycle"]["pre_listing_valuation_policy"] = "carry-old-last-value-through-final-ratio"
    frames["lifecycle"]["valuation_price_source"] = "known-old-last-over-final-ratio"
    frames["lifecycle"]["fractional_valuation_price"] = reference
    fraction = Decimal(120) * Decimal("1.234") - int(Decimal(120) * Decimal("1.234"))
    frames["lifecycle"]["uncredited_fractional_value_cny"] = float(fraction * Decimal(str(reference)))
    frames["lifecycle"]["fractional_value_upper_bound_cny"] = reference
    selected = frames["holdings"].symbol.eq("SZ000001") & frames["holdings"].trade_date.eq(DAYS[2])
    frames["holdings"].loc[selected, "close"] = reference
    frames["holdings"].loc[selected, "stale_quote"] = True
    frames["holdings"].loc[selected, "market_value"] = frames["holdings"].loc[selected, "shares"] * reference
    marked = frames["holdings"].groupby("trade_date").market_value.sum().reindex(DAYS, fill_value=0.).to_numpy()
    nav = frames["equity"].cash.to_numpy() + marked + frames["equity"].receivables.to_numpy()
    frames["equity"] = frames["equity"].assign(positions_value=marked, total_value=nav,
        daily_return=nav / np.r_[2000., nav[:-1]] - 1, cash_ratio=frames["equity"].cash.to_numpy()/nav)
    for name, frame in frames.items():
        frame.to_csv(folder / (name + ".csv"), index=False)
    raw = pd.DataFrame([dict(symbol=SYMBOL, trade_date=DAYS[0], open=10., close=10.),
                        dict(symbol=SYMBOL, trade_date=DAYS[1], open=7.5, close=7.5),
                        dict(symbol="SZ000001", trade_date=DAYS[2], open=np.nan, close=np.nan),
                        dict(symbol="SZ000001", trade_date=DAYS[2]+pd.offsets.BDay(), open=60., close=60.)])
    return frames, raw


def test_prelisting_ledger_uses_prior_old_mark_and_never_future_listing_price(module, tmp_path):
    folder = tmp_path / "account"
    _, raw = prelisting_exchange_ledger(folder)
    audit = module.validate_account(folder, parameters=PARAMS, raw_bars=raw, require_full=True)
    assert audit["all_passed"]
    assert audit["checks"]["lifecycle-prelisting-reference"]
    assert audit["independent_price_check"]["checked_lifecycle_prelisting_rows"] == 1
    raw.loc[raw.trade_date.gt(DAYS[2]), ["open", "close"]] = 600.
    assert module.validate_account(folder, parameters=PARAMS, raw_bars=raw)["all_passed"]
    # 旧股暂停报价时，沿已知原价和已确认现金/股数行动恢复旧mark；不跳到新股首日。
    raw.loc[raw.symbol.eq(SYMBOL) & raw.trade_date.eq(DAYS[1]), "close"] = np.nan
    audit = module.validate_account(folder, parameters=PARAMS, raw_bars=raw)
    assert audit["all_passed"] and audit["checks"]["lifecycle-prelisting-raw-old-reference"]
    raw.loc[raw.symbol.eq(SYMBOL) & raw.trade_date.eq(DAYS[0]), "close"] = 11.
    audit = module.validate_account(folder, parameters=PARAMS, raw_bars=raw)
    assert "lifecycle-prelisting-raw-old-reference" in {r["code"] for r in audit["issues"]}


@pytest.mark.parametrize("field,value,code", [
    ("pre_listing_valuation_policy", "future-listing-price", "lifecycle-prelisting-policy"),
    ("share_available_date", DAYS[2], "lifecycle-prelisting-policy"),
    ("fractional_valuation_price", 60., "lifecycle-prelisting-reference"),
])
def test_prelisting_ledger_tampering_is_not_hidden_by_consistent_nav(module, tmp_path, field, value, code):
    folder = tmp_path / "account"
    frames, raw = prelisting_exchange_ledger(folder)
    frames["lifecycle"].loc[0, field] = value
    frames["lifecycle"].to_csv(folder / "lifecycle.csv", index=False)
    audit = module.validate_account(folder, parameters=PARAMS, raw_bars=raw)
    assert not audit["all_passed"] and code in {r["code"] for r in audit["issues"]}


def test_prelisting_ledger_rejects_existing_new_holding_and_unlocked_or_false_marks(module, tmp_path):
    folder = tmp_path / "existing"
    _, raw = prelisting_exchange_ledger(folder, existing_new=True)
    assert not module.validate_account(folder, parameters=PARAMS, raw_bars=raw)["all_passed"]
    folder = tmp_path / "unlocked"
    frames, raw = prelisting_exchange_ledger(folder)
    frames["holdings"].loc[frames["holdings"].symbol.eq("SZ000001"), "available_shares"] = 148
    frames["holdings"].to_csv(folder / "holdings.csv", index=False)
    audit = module.validate_account(folder, parameters=PARAMS, raw_bars=raw)
    assert "holding-available-shares" in {r["code"] for r in audit["issues"]}
    frames, raw = prelisting_exchange_ledger(tmp_path / "quoted")
    raw.loc[raw.trade_date.eq(DAYS[2]) & raw.symbol.eq("SZ000001"), "open"] = 6.
    audit = module.validate_account(tmp_path / "quoted", parameters=PARAMS, raw_bars=raw)
    assert "lifecycle-raw-open" in {r["code"] for r in audit["issues"]}


def component_floor_ledger(folder, bonus=".015", capital=".025"):
    frames, _ = ledger(folder)
    exact_bo, exact_co = Decimal(100) * Decimal(bonus), Decimal(100) * Decimal(capital)
    bo, co = int(exact_bo), int(exact_co)
    fbo, fco = exact_bo - bo, exact_co - co
    taxed = bo + int(bool(fbo))
    multiple = Decimal(1) + Decimal(bonus) + Decimal(capital)
    price = float(Decimal(10) / multiple)
    tax, surcharge = taxed * .2, float((Decimal(taxed) - exact_bo) * Decimal('.2'))
    loss = float((fbo + fco) * Decimal(str(price)))
    tax_bound = .2 if fbo else 0.
    value_bound = int(bool(fbo)) * price + int(bool(fco)) * price
    frames["trades"] = frames["trades"].iloc[:1].copy()
    frames["cash"] = frames["cash"].iloc[:2].copy()
    claims = frames["receivables"].iloc[:0].copy()
    if tax:
        claim = frames["receivables"].iloc[1].to_dict()
        claim.update(gross_amount=0., tax_amount=tax, amount=-tax, bonus_shares=float(exact_bo),
            taxable_amount=float(taxed), bonus_taxable_shares=taxed, bonus_shares_credited=bo,
            bonus_shares_exact_decimal=str(exact_bo), bonus_tax_rounding_surcharge_cny=surcharge,
            bonus_tax_rounding_upper_bound_cny=tax_bound)
        claims = pd.DataFrame([claim])
        frames["cash"] = pd.concat([frames["cash"], pd.DataFrame([dict(trade_date=DAYS[2], event="stock_bonus_tax",
            symbol=SYMBOL, amount=-tax, cash_after=994.99-tax)])], ignore_index=True)
    frames["receivables"] = claims
    action = frames["actions"].iloc[0].to_dict()
    action.update(cash_per_share=0., pay_date=pd.NaT, share_multiplier=float(multiple), shares_after=100+bo+co,
        stock_bonus_rate=float(bonus), capital_conversion_rate=float(capital), stock_bonus_rate_decimal=bonus,
        capital_conversion_rate_decimal=capital, bonus_shares=float(exact_bo), bonus_shares_exact_decimal=str(exact_bo),
        bonus_shares_credited=bo, bonus_uncredited_fraction_decimal=str(fbo), capital_shares_exact_decimal=str(exact_co),
        capital_shares_credited=co, capital_uncredited_fraction_decimal=str(fco), bonus_taxable_shares=taxed,
        bonus_taxable_amount=taxed, bonus_tax_amount=tax, share_available_date=DAYS[2],
        bonus_tax_pay_date=DAYS[2] if tax else pd.NaT, bonus_tax_rounding_surcharge_cny=surcharge,
        bonus_tax_rounding_upper_bound_cny=tax_bound, fractional_valuation_price=price if fbo or fco else np.nan,
        fractional_valuation_price_source="raw-open" if fbo or fco else "not-needed",
        uncredited_fractional_value_cny=loss, fractional_value_upper_bound_cny=value_bound,
        fractional_pressure_value_cny=loss+surcharge, fractional_pressure_upper_bound_cny=value_bound+tax_bound,
        share_fractional_policy="component-floor-bonus-tax-ceil-conservative",receivable_created=-tax)
    frames["actions"] = pd.DataFrame([action])
    frames["holdings"] = pd.DataFrame(dict(symbol=SYMBOL,trade_date=DAYS, shares=[100,100+bo+co,100+bo+co],
        available_shares=[0,100,100+bo+co], close=[10.,price,price], market_value=[1000.,(100+bo+co)*price,(100+bo+co)*price], stale_quote=False))
    cash = np.array([994.99,994.99,994.99-tax])
    marked = frames["holdings"].market_value.to_numpy()
    outstanding = np.array([0.,-tax,0.])
    nav = cash+marked+outstanding
    frames["equity"] = frames["equity"].assign(cash=cash,positions_value=marked,receivables=outstanding,
        total_value=nav,daily_return=nav/np.r_[2000.,nav[:-1]]-1,cash_ratio=cash/nav)
    for name,frame in frames.items():
        frame.to_csv(folder/(name+'.csv'),index=False)
    return frames


def test_component_floor_and_ceil_tax_are_rebuilt_independently(module,tmp_path):
    folder=tmp_path/'account'
    component_floor_ledger(folder)
    audit=module.validate_account(folder,parameters=PARAMS,require_full=True)
    assert audit['all_passed'] and audit['component_fraction_events_checked']==1
    assert audit['checks']['component-credit'] and audit['checks']['bonus-taxable-shares']


@pytest.mark.parametrize('table,field,value,reason',[
    ('actions','bonus_shares_credited',2,'component-credit'),
    ('actions','uncredited_fractional_value_cny',0.,'component-fraction-pressure'),
    ('receivables','tax_amount',.3,'claim-tax'),
    ('receivables','bonus_taxable_shares',1,'bonus-taxable-shares'),
])
def test_component_receipt_and_tax_reports_cannot_override_the_contract(module,tmp_path,table,field,value,reason):
    folder=tmp_path/'account'
    frames=component_floor_ledger(folder)
    frames[table].loc[0,field]=value
    frames[table].to_csv(folder/(table+'.csv'),index=False)
    audit=module.validate_account(folder,parameters=PARAMS)
    assert not audit['all_passed'] and reason in {r['code'] for r in audit['issues']}


@pytest.mark.parametrize('bonus,capital',[('0','.143'),('.2','.3')])
def test_pure_conversion_or_integer_components_have_no_extra_bonus_tax_pressure(module,tmp_path,bonus,capital):
    folder=tmp_path/'account'
    component_floor_ledger(folder,bonus,capital)
    audit=module.validate_account(folder,parameters=PARAMS)
    assert audit['all_passed']
    assert audit['component_bonus_tax_rounding_surcharge_cny']==0.
