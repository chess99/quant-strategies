import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd


MODULE_PATH = Path(__file__).resolve().parents[1] / "data_inputs.py"
SPEC = importlib.util.spec_from_file_location("bank_quality_data_inputs", MODULE_PATH)
MODULE = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)


def financial_rows():
    return pd.DataFrame(
        {
            "symbol": ["AAA"] * 7,
            "report_date": pd.to_datetime(
                ["2020-12-31", "2021-12-31", "2022-12-31", "2023-03-31",
                 "2022-12-31", "2023-03-31", "2022-03-31"]
            ),
            "notice_date": pd.to_datetime(
                ["2021-03-30", "2022-03-30", "2023-03-30", "2023-04-28",
                 "2023-08-01", "2023-08-01", "2022-04-28"]
            ),
            "is_annual": [True, True, True, False, True, False, False],
            "roe": [10.0, 11.0, 12.0, 3.0, 99.0, 99.0, 2.5],
            "parent_net_profit": [100, 110, 121, 40, 9999, 9999, 30],
            "basic_eps": [1, 1.1, 1.21, 0.4, 99, 99, 0.3],
        }
    )


def test_financial_snapshot_uses_only_visible_revisions_and_fiscal_annual_roe():
    frame = MODULE.financial_snapshot(financial_rows(), "2023-05-01")
    row = frame.set_index("symbol").loc["AAA"]
    assert row.annual_roe == 12.0
    assert row.annual_roe_3y_mean == 11.0
    assert row.annual_roe_3y_min == 10.0
    assert row.annual_roe_count == 3
    assert np.isclose(row.annual_profit_growth, 0.1)
    assert np.isclose(row.latest_profit_growth_yoy, 1 / 3)
    assert row.financial_notice_date == pd.Timestamp("2023-04-28")
    assert row.latest_report_date == pd.Timestamp("2023-03-31")


def test_missing_middle_fiscal_year_does_not_count_as_three_consecutive_years():
    rows = financial_rows()
    rows = rows[rows.report_date != pd.Timestamp("2021-12-31")]
    row = MODULE.financial_snapshot(rows, "2023-05-01").iloc[0]
    assert row.annual_roe_count == 2
    assert np.isnan(row.annual_roe_3y_mean)
    assert np.isnan(row.annual_profit_growth)


def test_bank_membership_respects_industry_and_listing_intervals():
    industry = pd.DataFrame(
        {
            "symbol": ["AAA", "BBB", "CCC"],
            "classification": ["sw_l1"] * 3,
            "industry_code": ["480000"] * 3,
            "start_date": pd.to_datetime(["2015-01-01", "2016-01-01", "2010-01-01"]),
            "end_date": pd.to_datetime(["2099-12-31", "2099-12-31", "2014-12-31"]),
        }
    )
    master = pd.DataFrame(
        {
            "symbol": ["AAA", "BBB", "CCC"],
            "asset_type": ["stock"] * 3,
            "listing_date": pd.to_datetime(["2015-01-01", "2016-01-01", "2010-01-01"]),
            "delisting_date": pd.to_datetime([None, None, "2014-12-31"]),
        }
    )
    assert MODULE.bank_symbols_on(industry, master, "2015-06-01") == ["AAA"]
    assert MODULE.bank_symbols_on(industry, master, "2016-06-01") == ["AAA", "BBB"]


def test_dividend_yield_inputs_adjust_old_cash_to_current_share_units_without_future():
    actions = pd.DataFrame(
        {
            "symbol": ["AAA"] * 4,
            "action_date": pd.to_datetime(["2022-06-01", "2022-12-01", "2023-06-01", "2024-06-01"]),
            "action_type": ["cash_dividend", "stock_dividend", "cash_dividend", "stock_dividend"],
            "cash_per_share": [1.0, np.nan, 0.6, np.nan],
            "share_multiplier": [np.nan, 2.0, np.nan, 2.0],
        }
    )
    result = MODULE.trailing_dividend_per_share(actions, "2023-06-02", days=730)
    assert np.isclose(result.loc["AAA"], 1.1)


def test_latest_valuation_does_not_take_future_or_stale_price():
    valuations = pd.DataFrame(
        {
            "symbol": ["AAA", "AAA", "BBB"],
            "trade_date": pd.to_datetime(["2023-05-04", "2023-05-08", "2023-04-01"]),
            "pb": [0.5, 99.0, 0.7],
        }
    )
    frame = MODULE.valuation_snapshot(valuations, "2023-05-05", max_age_days=7)
    assert list(frame.symbol) == ["AAA"]
    assert frame.iloc[0].pb == 0.5


def test_special_metrics_use_latest_nonmissing_visible_value_per_field():
    rows = pd.DataFrame(
        {
            "symbol": ["AAA"] * 3,
            "report_date": pd.to_datetime(["2022-12-31", "2023-03-31", "2023-06-30"]),
            "notice_date": pd.to_datetime(["2023-03-30", "2023-04-28", "2023-08-30"]),
            "npl_ratio": [1.2, 1.3, 99.0],
            "net_interest_margin": [1.8, np.nan, 99.0],
        }
    )
    row = MODULE.special_snapshot(rows, "2023-05-01").iloc[0]
    assert row.npl_ratio == 1.3
    assert row.net_interest_margin == 1.8
    assert row.npl_ratio_notice_date == pd.Timestamp("2023-04-28")
    assert row.net_interest_margin_notice_date == pd.Timestamp("2023-03-30")


def test_special_normalization_retains_notice_dates_and_percentage_units():
    records = [{"REPORT_DATE": "2023-12-31", "NOTICE_DATE": "2024-03-29",
                "UPDATE_DATE": "2024-03-29", "NONPERLOAN": "1.25",
                "BLDKBBL": 250.0, "HXYJBCZL": 9.5, "NEWCAPITALADER": 13.0,
                "NET_INTEREST_MARGIN": 1.8, "BPS": 10.0}]
    row = MODULE.normalize_bank_special("AAA", records).iloc[0]
    assert row.npl_ratio == 1.25
    assert row.provision_coverage == 250.0
    assert row.cet1_ratio == 9.5
    assert row.notice_date == pd.Timestamp("2024-03-29")
def test_bonus_tax_distinguishes_red_shares_from_capital_transfer():
    rows = [{"SECURITY_CODE":"002807", "ASSIGN_PROGRESS":"实施分配",
             "EX_DIVIDEND_DATE":"2019-04-17", "BONUS_RATIO":2., "IT_RATIO":0.},
            {"SECURITY_CODE":"002807", "ASSIGN_PROGRESS":"实施分配",
             "EX_DIVIDEND_DATE":"2020-04-17", "BONUS_RATIO":0., "IT_RATIO":2.}]
    result = MODULE.taxable_bonus_rows(rows)
    assert result.taxable_stock_dividend_per_old_share.tolist() == [.2]
