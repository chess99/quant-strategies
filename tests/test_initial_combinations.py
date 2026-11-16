"""真实组合runner历史边界及登记守恒。"""

import importlib.util
from pathlib import Path

import pandas as pd


def module():
    path=Path(__file__).resolve().parents[1]/'studies/factor-research/run_initial_combinations.py'
    spec=importlib.util.spec_from_file_location('initial_combination_test',path)
    result=importlib.util.module_from_spec(spec);spec.loader.exec_module(result);return result


def test_historical_fit_never_uses_final_maturity_for_boundary_crossing_label():
    labels=pd.DataFrame(dict(forecast_date=pd.to_datetime(['2020-12-01','2020-12-23']),
        label_end=pd.to_datetime(['2020-12-30','2021-01-25'],utc=True),
        horizon=[20,20],status=['ok','ok'],matured=[True,True],gross_return=[.1,.2]))
    result=module().mature_before(labels,'2021-01-01T00:00:00+08:00')
    assert result.status.tolist()==['ok','not_matured']
    assert pd.isna(result.gross_return.iloc[1])
    pd.testing.assert_frame_equal(result,module().mature_before(labels,'2021-01-01'))


def test_validation_end_cannot_cross_registered_2023_outer_boundary():
    plan=module().load_plan()
    assert plan['train_start']=='2018-01-02' and plan['validation_start']=='2021-01-01'
    assert plan['fit_cutoff']=='2023-01-01T00:00:00+08:00'
    assert plan['outer_statistics_allowed'] is False
    assert len(plan['models'])==5
