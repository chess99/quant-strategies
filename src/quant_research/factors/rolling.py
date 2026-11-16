"""已冻结组合的年度因果拟合；仅产生预测，不评分外层结果。"""

import numpy as np
import pandas as pd

from .combinations import fit_combinations,outer_refit,predict_combinations


def fold_schedule(end='2026-10-23'):
    last=pd.Timestamp(end).normalize()
    if not pd.Timestamp('2023-01-01')<=last<=pd.Timestamp('2026-12-31'):
        raise ValueError('registered outer window is2023 through2026')
    return [dict(year=year,train_start=f'{year-5}-01-01',validation_start=f'{year-2}-01-01',
        test_start=f'{year}-01-01',test_end=min(pd.Timestamp(year,12,31),last).date().isoformat())
        for year in range(2023,last.year+1)]


def mature_labels(labels,cutoff):
    result=labels.copy();cutoff=pd.Timestamp(cutoff)
    if cutoff.tzinfo is None:cutoff=cutoff.tz_localize('Asia/Shanghai')
    ends=pd.to_datetime(result.label_end,utc=True);known=ends.lt(cutoff)
    result['matured']=result.matured & known
    result.loc[~known,'status']='not_matured';result.loc[~known,'gross_return']=np.nan
    return result


def fit_predict_fold(features,labels,definitions,fold,*,excluded_families=(),
                     fit_function=fit_combinations,refit_function=outer_refit,
                     predict_function=predict_combinations):
    """调用者在完整交易协议冻结后调用；模型不会接收本年或未来目标。"""
    begin,valid,test,end=(pd.Timestamp(fold[name]) for name in
        ('train_start','validation_start','test_start','test_end'))
    if not begin<valid<test<=end:raise ValueError('invalid chronological fold')
    if valid!=begin+pd.DateOffset(months=36) or test!=valid+pd.DateOffset(months=24):
        raise ValueError('registered36+24 month windows changed')
    available_dates=pd.DatetimeIndex(features.eligibility.forecast_date.unique()).sort_values()
    train_dates=available_dates[(available_dates>=begin)&(available_dates<valid)]
    valid_dates=available_dates[(available_dates>=valid)&(available_dates<test)]
    test_dates=available_dates[(available_dates>=test)&(available_dates<=end)]
    if not len(train_dates) or not len(valid_dates) or not len(test_dates):
        raise ValueError('fold lacks registered train/validation/prediction dates')
    targets=labels.loc[labels.forecast_date.ge(begin)&labels.forecast_date.lt(test)&labels.horizon.eq(20)].copy()
    train_labels=mature_labels(targets.loc[targets.forecast_date.lt(valid)],valid)
    valid_labels=mature_labels(targets.loc[targets.forecast_date.ge(valid)],test)
    fitted=fit_function(features.subset(train_dates),train_labels,
        features.subset(valid_dates),valid_labels,definitions,excluded_families=excluded_families)
    # 验证选定以后仅数值系数可用全部当时成熟过去目标重拟合；方向及代表不动。
    past_labels=mature_labels(targets,test)
    released=(refit_function(fitted,features.subset(train_dates.union(valid_dates)),past_labels)
              if fitted.selected_model is not None else fitted)
    predictions=predict_function(released,features.subset(test_dates)).copy()
    if not predictions.forecast_date.between(test,end).all():
        raise ValueError('prediction escaped outer fold')
    audit=dict(year=fold['year'],windows=dict(fold),selected_learning_model=fitted.selected_model,
        selection_status=fitted.selection_status,signs=dict(fitted.signs),
        representatives=list(fitted.representatives),fit_audit=fitted.audit,
        excluded_families=list(excluded_families),train_forecast_dates=len(train_dates),
        validation_forecast_dates=len(valid_dates),prediction_forecast_dates=len(test_dates),
        train_target_cutoff=valid.isoformat(),refit_target_cutoff=test.isoformat(),
        outer_targets_scored=False)
    predictions['outer_year']=fold['year']
    return dict(predictions=predictions,audit=audit)
