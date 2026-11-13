import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest


def load():
    path = Path(__file__).parents[1] / "pit_valuation.py"
    spec = importlib.util.spec_from_file_location("bank_pit_valuation", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def quote(dates, prices):
    return pd.DataFrame({"symbol":"A", "trade_date":pd.to_datetime(dates), "close":prices})


def basic_bps(module):
    return module.normalize_bps_rows("A", [
        {"REPORT_DATE":"2017-09-30", "NOTICE_DATE":"2017-10-28", "BPS":10., "TOTAL_SHARE":999},
        {"REPORT_DATE":"2017-12-31", "NOTICE_DATE":"2018-03-20", "BPS":12., "TOTAL_SHARE":999}])


def test_bps_is_never_visible_before_announcement_and_deadline():
    module = load()
    bps = basic_bps(module)
    q = quote(["2018-01-02","2018-03-21","2018-04-30"], [20.,20.,20.])
    panel = module.pit_valuation_panel(bps,q,pd.DataFrame(),pd.DataFrame())
    assert panel.pb.tolist() == pytest.approx([2.,2.,20/12])
    notice = module.valuation_asof(bps,q,pd.DataFrame(),pd.DataFrame(),"2018-03-21",
                                 availability_policy="notice")
    assert notice.pb.iloc[0] == pytest.approx(20/12)
    assert panel.bps_available_date.iloc[-1] == pd.Timestamp("2018-04-30")


def test_revision_policy_delays_later_revised_record():
    module = load()
    bps = module.normalize_bps_rows("A", [{"REPORT_DATE":"2017-12-31",
        "NOTICE_DATE":"2018-01-15", "UPDATE_DATE":"2020-04-24", "BPS":12.}])
    q = quote(["2018-05-02","2020-04-24"],[20.,20.])
    panel = module.pit_valuation_panel(bps,q,pd.DataFrame(),pd.DataFrame(),
                                      availability_policy="revision", max_report_age_days=1000)
    assert np.isnan(panel.pb.iloc[0])
    assert panel.pb.iloc[1] == pytest.approx(20/12)


def test_cash_default_does_not_double_deduct_already_recognised_dividend():
    module = load()
    bps = module.normalize_bps_rows("A", [{"REPORT_DATE":"2021-06-30",
        "NOTICE_DATE":"2021-08-13", "BPS":26.60}])
    q = quote(["2021-09-01"],[50.])
    actions = pd.DataFrame([dict(symbol="A",action_date="2021-07-13",action_type="cash_dividend",
                                 cash_per_share=1.253)])
    default = module.valuation_asof(bps,q,actions,pd.DataFrame(),"2021-09-01")
    sensitivity = module.valuation_asof(bps,q,actions,pd.DataFrame(),"2021-09-01",cash_policy="ex_date")
    assert default.adjusted_bps.iloc[0] == 26.60
    assert sensitivity.adjusted_bps.iloc[0] == pytest.approx(26.60-1.253)


def test_cash_then_bonus_then_rights_and_only_post_report_actions():
    module = load()
    bps = module.normalize_bps_rows("A", [{"REPORT_DATE":"2020-12-31",
        "NOTICE_DATE":"2021-03-20", "BPS":10.}])
    q = quote(["2021-04-30","2021-06-01"],[10.,10.])
    actions = pd.DataFrame([
        dict(symbol="A", action_date="2020-06-01", action_type="bonus",share_multiplier=2.),
        dict(symbol="A", action_date="2021-05-01", action_type="cash_dividend",cash_per_share=1.),
        dict(symbol="A", action_date="2021-05-01", action_type="bonus",share_multiplier=2.)])
    rights = pd.DataFrame([dict(symbol="A",ex_date="2021-05-20",ratio_per_10=2.,subscription_price=3.)])
    panel = module.pit_valuation_panel(bps,q,actions,rights,cash_policy="ex_date")
    assert panel.adjusted_bps.tolist() == pytest.approx([10.,(4.5+.2*3)/1.2])
    assert panel.n_share_adjustments.tolist() == [0,1]
    assert panel.n_rights_adjustments.tolist() == [0,1]


def test_old_report_revision_cannot_replace_newer_report():
    module = load()
    bps = module.normalize_bps_rows("A", [
        {"REPORT_DATE":"2020-12-31", "NOTICE_DATE":"2021-03-20", "BPS":10.},
        {"REPORT_DATE":"2021-03-31", "NOTICE_DATE":"2021-04-30", "BPS":11.},
        {"REPORT_DATE":"2020-12-31", "NOTICE_DATE":"2021-05-10", "BPS":99.}])
    q = quote(["2021-05-11"],[22.])
    row = module.valuation_asof(bps,q,pd.DataFrame(),pd.DataFrame(),"2021-05-11").iloc[0]
    assert row.reported_bps == 11.
    assert row.pb == 2.


def test_future_report_or_corporate_action_does_not_rewrite_panel_prefix():
    module = load()
    bps = basic_bps(module)
    q = quote(["2018-01-02","2018-03-21","2018-04-30"],[20.,20.,20.])
    actions = pd.DataFrame([dict(symbol="A",action_date="2018-04-30",action_type="bonus",share_multiplier=2.)])
    full = module.pit_valuation_panel(bps,q,actions,pd.DataFrame())
    prefix = module.pit_valuation_panel(bps,q.iloc[:2],actions,pd.DataFrame())
    pd.testing.assert_frame_equal(full.iloc[:2].reset_index(drop=True),prefix)


def test_missing_stale_or_nonpositive_bps_never_fabricate_valid_pb():
    module = load()
    bps = module.normalize_bps_rows("A", [{"REPORT_DATE":"2017-09-30", "NOTICE_DATE":"2017-10-28", "BPS":0.}])
    q = quote(["2018-01-02"],[20.])
    assert module.pit_valuation_panel(bps,q,pd.DataFrame(),pd.DataFrame()).pb.isna().all()
    assert module.valuation_asof(basic_bps(module),quote(["2021-01-01"],[20.]),pd.DataFrame(),
                                 pd.DataFrame(),"2021-01-01").pb.isna().all()


def test_all_total_share_is_diagnostic_not_used_to_restate_bps():
    module = load()
    bps = module.normalize_bps_rows("A", [{"REPORT_DATE":"2020-12-31", "NOTICE_DATE":"2021-03-20",
        "BPS":10., "TOTAL_SHARE":999999999999, "TOTAL_EQUITY_PK":1.}])
    row = module.valuation_asof(bps,quote(["2021-05-01"],[20.]),pd.DataFrame(),pd.DataFrame(),"2021-05-01").iloc[0]
    assert row.adjusted_bps == 10.
    assert row.pb == 2.


def test_publication_share_basis_avoids_double_adjusting_post_period_bonus():
    module = load()
    bps = module.normalize_bps_rows("A", [{"REPORT_DATE":"2018-06-30",
        "NOTICE_DATE":"2018-08-25", "BPS":12.15}])
    q = quote(["2018-09-03"],[12.15])
    actions = pd.DataFrame([dict(symbol="A",action_date="2018-07-17",action_type="bonus",
                                 share_multiplier=1.4)])
    main = module.valuation_asof(bps,q,actions,pd.DataFrame(),"2018-09-03")
    sensitivity = module.valuation_asof(bps,q,actions,pd.DataFrame(),"2018-09-03",share_basis="report")
    assert main.pb.iloc[0] == 1.
    assert sensitivity.pb.iloc[0] == pytest.approx(1.4)
    assert main.bps_share_basis_date.iloc[0] == pd.Timestamp("2018-08-25")
