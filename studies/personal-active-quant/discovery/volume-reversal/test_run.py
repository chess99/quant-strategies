from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

spec = spec_from_file_location("volume_reversal_run", Path(__file__).with_name("run.py"))
run = module_from_spec(spec)
spec.loader.exec_module(run)


def test_volume_threshold_excludes_today_and_retains_equality_as_control():
    dates = pd.bdate_range("2018-01-01", periods=65)
    index = pd.DataFrame({"close": 100 * 0.98 ** np.arange(65), "amount": 100.0}, index=dates)
    index.loc[dates[61], "amount"] = 101
    aligned = run.classify(index, dates, dates[0], dates[-1])
    assert not aligned.loc[dates[60], "high_amount"]
    assert aligned.loc[dates[61], "high_amount"]
    assert dates[59] not in aligned.index
    assert dates[63] not in aligned.index


def test_matching_is_with_replacement_and_breaks_ties_by_earliest():
    dates = pd.to_datetime(["2018-03-06", "2018-02-02", "2018-01-02", "2018-01-05", "2019-01-03", "2018-05-04"])
    observed = pd.DataFrame({"index_return": [-.02, -.021, -.019, -.021, -.02, -.019],
                             "high_amount": [True, False, False, True, False, True]}, index=dates)
    paired = run.match(observed)
    assert paired["control_date"].tolist() == [dates[1], dates[2], dates[2]]


def test_no_skip_of_missing_bar_and_exit_ex_date_dividend():
    dates = pd.bdate_range("2018-01-01", periods=5)
    etf = pd.DataFrame({"open": [10, 10, 9, 9], "close": [10, 10, 9, 9]},
                       index=dates.delete(3))
    dividend = pd.Series([1.0, 0.5], index=dates[[2, 1]])
    priced = run.price_windows(etf, dividend, dates)
    assert priced.loc[dates[0], "gross"] == pytest.approx(0)
    assert priced.loc[dates[0], "intraday"] == pytest.approx(0)
    assert priced.loc[dates[0], "overnight"] == pytest.approx(0)
    assert pd.isna(priced.loc[dates[1], "gross"])
    assert pd.isna(priced.loc[dates[2], "gross"])
