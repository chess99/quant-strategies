import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd


def module():
    path = Path(__file__).parents[1] / "macro.py"
    spec = importlib.util.spec_from_file_location("bank_extended_macro", path)
    loaded = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = loaded
    spec.loader.exec_module(loaded)
    return loaded


def raw_pmi(start="2017-01", periods=48):
    dates = pd.period_range(start, periods=periods, freq="M")
    return pd.DataFrame({"月份": [f"{d.year}年{d.month:02}月份" for d in dates],
                         "制造业-指数": np.arange(periods) + 40.})


def raw_rates():
    dates = pd.bdate_range("2016-01-01", "2021-01-31")
    return pd.DataFrame({"日期": dates, "中国国债收益率10年": 3.})


def test_pmi_not_visible_until_seven_calendar_days_after_period_end():
    m = module()
    data = m.normalize_macro_data(raw_pmi(), raw_rates())
    early = m.macro_snapshot(data, "2020-10-06")
    released = m.macro_snapshot(data, "2020-10-07")
    assert early["pmi_report_date"] == pd.Timestamp("2020-08-31")
    assert released["pmi_report_date"] == pd.Timestamp("2020-09-30")
    assert released["pmi_available_date"] == pd.Timestamp("2020-10-07")
    assert released["pmi_percentile_36m"] > .98


def test_future_changes_do_not_change_snapshot():
    m = module()
    first = raw_pmi()
    second = first.copy()
    second.loc[second.index > 40, "制造业-指数"] = 10000.
    a = m.macro_snapshot(m.normalize_macro_data(first, raw_rates()), "2020-06-01")
    b = m.macro_snapshot(m.normalize_macro_data(second, raw_rates()), "2020-06-01")
    assert a == b


def test_rates_exclude_current_partial_month_and_ties_have_midrank():
    m = module()
    data = m.normalize_macro_data(raw_pmi(), raw_rates())
    row = m.macro_snapshot(data, "2020-06-15")
    assert row["bond_10y_report_date"] == pd.Timestamp("2020-05-29")
    assert row["bond_10y_available_date"] == pd.Timestamp("2020-05-29")
    assert row["bond_10y_percentile_36m"] == .5
    assert row["bond_10y"] == 3.


def test_pmi_window_needs_36_contiguous_nonmissing_months():
    m = module()
    raw = raw_pmi()
    raw.loc[raw.index == 25, "制造业-指数"] = np.nan
    row = m.macro_snapshot(m.normalize_macro_data(raw, raw_rates()), "2020-10-07")
    assert np.isnan(row["pmi_percentile_36m"])


def test_short_history_has_no_derived_percentile():
    m = module()
    data = m.normalize_macro_data(raw_pmi(start="2020-01", periods=4), raw_rates())
    row = m.macro_snapshot(data, "2020-05-08")
    assert row["pmi"] == 43.
    assert np.isnan(row["pmi_percentile_36m"])


def test_weekend_carry_rows_do_not_hide_the_last_known_weekday():
    m = module()
    rates = pd.concat([raw_rates(),pd.DataFrame({"日期":[pd.Timestamp("2020-05-31")],
                                               "中国国债收益率10年":[999.]})],ignore_index=True)
    row = m.macro_snapshot(m.normalize_macro_data(raw_pmi(),rates),"2020-05-29")
    assert row["bond_10y_report_date"] == pd.Timestamp("2020-05-29")
    assert row["bond_10y"] == 3.
