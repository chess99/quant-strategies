"""外层拟合的因果边界；不读取真实2023+成绩。"""

from types import SimpleNamespace

import numpy as np
import pandas as pd

from quant_research.factors.combinations import RankedFeatures
from quant_research.factors.rolling import fold_schedule,fit_predict_fold,mature_labels


def data():
    dates=pd.to_datetime(['2018-06-01','2020-12-30','2021-06-01','2022-12-30','2023-06-01','2024-06-03'])
    index=pd.MultiIndex.from_product([dates,['A']],names=['forecast_date','symbol'])
    x=pd.DataFrame({'f':np.arange(len(index))/len(index)},index=index)
    e=index.to_frame(index=False).assign(feature_eligible=True)
    ranked=RankedFeatures(x,x.copy(),e,pd.DataFrame({'forecast_date':dates,'factor_id':'f','fraction':1.}))
    labels=e.assign(horizon=20,status='ok',matured=True,gross_return=np.arange(len(e)))
    labels['label_end']=pd.DatetimeIndex(dates+pd.Timedelta(days=30)).tz_localize('Asia/Shanghai')
    return ranked,labels


def test_schedule_is_registered_36_24_annual_and_partial2026():
    folds=fold_schedule('2026-10-23')
    assert [x['year'] for x in folds]==[2023,2024,2025,2026]
    assert folds[0]['train_start']=='2018-01-01' and folds[0]['validation_start']=='2021-01-01'
    assert folds[0]['test_start']=='2023-01-01'
    assert folds[-1]['test_end']=='2026-10-23'


def test_actual_label_end_purges_both_boundaries_but_past_refit_can_recover_old_boundary():
    ranked,labels=data();calls={}
    fitted=SimpleNamespace(selected_model='ridge:1',selection_status='identified',signs={'f':1},
                          representatives=('f',),audit={})
    def fit(train,y_train,valid,y_valid,definitions,**kwargs):
        assert train.values.index.get_level_values(0).max()<pd.Timestamp('2021-01-01')
        assert not y_train.iloc[-1].matured and not y_valid.iloc[-1].matured
        calls['exclusions']=kwargs['excluded_families'];return fitted
    def refit(result,past,y):
        old=y.forecast_date.eq('2020-12-30');assert y.loc[old,'matured'].all()
        assert not y.loc[y.forecast_date.eq('2022-12-30'),'matured'].any()
        return result
    def predict(result,test):
        assert test.values.index.get_level_values(0).unique().tolist()==[pd.Timestamp('2023-06-01')]
        return test.eligibility.assign(simple=.3,selected=.4)
    result=fit_predict_fold(ranked,labels,[],fold_schedule('2026-10-23')[0],
        excluded_families=['example'],fit_function=fit,refit_function=refit,predict_function=predict)
    assert len(result['predictions'])==1 and calls['exclusions']==['example']
    assert result['audit']['outer_targets_scored'] is False


def test_future_labels_never_reach_first_fold_fit_or_prediction_inputs():
    ranked,labels=data();before=mature_labels(labels,'2023-01-01')
    labels.loc[labels.forecast_date.ge('2023-01-01'),'gross_return']=99999
    left=before[before.forecast_date.lt('2023-01-01')]
    right=mature_labels(labels,'2023-01-01');right=right[right.forecast_date.lt('2023-01-01')]
    pd.testing.assert_frame_equal(left,right)
