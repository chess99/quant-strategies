"""训练统计不得消费验证/外层标签；共同覆盖由当时特征决定。"""

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd


def module():
    path = Path(__file__).resolve().parents[1] / "studies/factor-research/evaluate_initial_factors.py"
    spec = importlib.util.spec_from_file_location("initial_eval_test", path)
    out = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(out)
    return out


def test_historical_maturity_is_recomputed_instead_of_trusting_final_asof_flag():
    f = pd.DataFrame(dict(forecast_date=pd.to_datetime(["2020-12-01", "2020-12-23", "2023-01-03"]),
        label_end=pd.to_datetime(["2020-12-30", "2021-01-25", "2023-02-02"], utc=True),
        matured=[True]*3, status=["ok"]*3, gross_return=[.1]*3))
    out = module().training_labels(f)
    assert len(out) == 2
    assert out.status.tolist() == ["ok", "not_matured"]
    assert pd.isna(out.gross_return.iloc[1])


def test_by_adjustment_retains_undefined_tests_and_uses_complete_valid_family():
    result = module().by_adjust([.001, .01, .2, None])
    harmonic = 1 + .5 + 1/3
    assert result[0] == .001*3*harmonic
    assert result[1] == .01*3*harmonic/2
    assert result[2] == .2*harmonic
    assert result[3] is None


def test_own_common_cohorts_do_not_drop_unknown_labels():
    f = pd.DataFrame(dict(symbol=["A","B"], forecast_date=pd.to_datetime(["2020-01-03"]*2),
        factor_id=["f"]*2, value=[1.,2.], feature_eligible=[True,True]))
    c = pd.DataFrame(dict(symbol=["A","B"], forecast_date=pd.to_datetime(["2020-01-03"]*2),
        cohort_eligible=[True,True], common16_feature_eligible=[True,False],
        industry=["x","x"], total_market_cap=[1.,2.], is_st=[False,False]))
    assert len(module().join_context(f,c,'own')) == 2
    assert len(module().join_context(f,c,'common16')) == 1


def test_output_json_handles_nonfinite_statistics_as_unknown():
    assert module().plain(dict(x=np.nan,y=np.float64(.1))) == dict(x=None,y=.1)
