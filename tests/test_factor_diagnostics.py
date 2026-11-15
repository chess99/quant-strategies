"""逐期信息诊断与按日期抽块推断；只用合成数值。"""

import math

import numpy as np
import pandas as pd
import pytest

from quant_research.factors.diagnostics import diagnose_frame, summarize_ic


def frame(n=100,date="2020-01-02"):
    return pd.DataFrame(dict(symbol=[f"SH{600000+i}" for i in range(n)],
        forecast_date=pd.Timestamp(date),value=np.arange(n,dtype=float),
        gross_return=np.arange(n,dtype=float)/1000,status="ok",matured=True,
        feature_status="ok",feature_eligible=True))


def test_per_date_raw_ic_and_quintiles_follow_registered_average_percentile_rank():
    row=diagnose_frame(frame(),"test").iloc[0]
    assert row.n_requested==row.n_pairs==100
    assert row.ic_raw==pytest.approx(1.) and row.raw_status=="ok"
    assert [row[f"q{i}_n"] for i in range(1,6)]==[20]*5
    assert [row[f"q{i}_mean"] for i in range(1,6)]==pytest.approx([
        np.mean(np.arange(start,start+20)/1000) for start in range(0,100,20)])
    assert row.adjusted_status=="missing_controls" and np.isnan(row.ic_adjusted)


def test_constant_signal_keeps_ties_in_one_group_without_future_tie_breaking():
    source=frame();source["value"]=1.
    row=diagnose_frame(source,"constant").iloc[0]
    assert row.raw_status=="constant_signal" and np.isnan(row.ic_raw)
    assert [row[f"q{i}_n"] for i in range(1,6)]==[0,0,100,0,0]
    assert np.isnan(row.q1_mean) and row.q3_mean==pytest.approx(source.gross_return.mean())


def test_ties_are_not_split_even_when_some_quintiles_are_empty():
    source=frame();source["value"]=np.repeat([0.,1.],[80,20])
    row=diagnose_frame(source,"ties").iloc[0]
    assert sum(row[f"q{i}_n"] for i in range(1,6))==100
    assert sum(row[f"q{i}_n"]>0 for i in range(1,6))==2
    assert 80 in [row[f"q{i}_n"] for i in range(1,6)]


def test_status_maturity_feature_content_and_nonfinite_values_share_one_raw_pair_mask():
    source=frame()
    source.loc[0,"status"]="blocked"
    source.loc[1,"matured"]=False
    source.loc[2,"feature_status"]="missing_input"
    source.loc[3,"feature_eligible"]=False
    source.loc[4,"value"]=np.nan
    source.loc[5,"gross_return"]=np.inf
    row=diagnose_frame(source,"masked").iloc[0]
    assert row.n_requested==100 and row.n_pairs==94
    assert sum(row[f"q{i}_n"] for i in range(1,6))==94
    assert row.ic_raw==pytest.approx(1.)


def test_dates_with_fewer_than_fifty_pairs_are_preserved_without_formal_ic():
    source=pd.concat([frame(49),frame(50,"2020-02-03")],ignore_index=True)
    out=diagnose_frame(source,"counts").set_index("forecast_date")
    assert len(out)==2
    assert out.loc["2020-01-02","raw_status"]=="insufficient_pairs"
    assert np.isnan(out.loc["2020-01-02","ic_raw"])
    assert out.loc["2020-02-03","raw_status"]=="ok"


def test_missing_target_factor_rows_preserve_the_requested_date_grid():
    source=frame();source["factor_id"]="other"
    out=diagnose_frame(source,"missing")
    assert len(out)==1 and out.iloc[0].n_requested==0
    assert out.iloc[0].raw_status=="insufficient_pairs"


def test_duplicate_security_date_requires_explicit_trial_or_horizon_filter():
    source=pd.concat([frame(),frame().iloc[:1]],ignore_index=True)
    with pytest.raises(ValueError,match="duplicate"):
        diagnose_frame(source,"duplicate")


def test_other_factor_rows_do_not_duplicate_the_selected_factor():
    source=pd.concat([frame().assign(factor_id="one"),frame().assign(factor_id="two")],ignore_index=True)
    out=diagnose_frame(source,"one")
    assert len(out)==1 and out.iloc[0].n_pairs==100


def controlled_frame(n=120):
    rng=np.random.default_rng(123)
    source=frame(n)
    source["industry"]=np.tile(["C","A","B"],n//3)
    source["total_market_cap"]=np.exp(rng.normal(20,1,n))
    source["value"]=np.log(source.total_market_cap)+rng.normal(0,.7,n)
    source["gross_return"]=.01*source.value+rng.normal(0,.02,n)
    return source


def test_partial_rank_ic_is_pearson_of_ols_residuals_not_reranked_residuals():
    source=controlled_frame();row=diagnose_frame(source,"partial").iloc[0]
    # 独立矩阵投影oracle；特意同时算错误的残差再排名，防止混淆两种定义。
    ranked=source[["value","gross_return"]].rank(method="average",pct=True).to_numpy()
    cap=np.log(source.total_market_cap.to_numpy());cap=(cap-cap.mean())/cap.std(ddof=0)
    design=np.column_stack([np.ones(len(source)),source.industry.eq("B"),source.industry.eq("C"),cap])
    residual=ranked-design@np.linalg.pinv(design)@ranked
    expected=np.corrcoef(residual.T)[0,1]
    wrong=pd.DataFrame(residual).corr(method="spearman").iloc[0,1]
    assert abs(expected-wrong)>1e-5
    assert row.ic_adjusted==pytest.approx(expected,abs=1e-12)
    assert row.adjusted_rank==4 and row.residual_df==116
    assert row.paired_raw_ic==pytest.approx(source.value.corr(source.gross_return,method="spearman"))


def test_style_cohort_and_paired_raw_use_the_same_visible_control_rows():
    source=controlled_frame()
    source.loc[:4,"industry"]=None
    source.loc[5:9,"total_market_cap"]=0.
    source.loc[10:14,"total_market_cap"]=np.nan
    row=diagnose_frame(source,"paired").iloc[0]
    paired=source.iloc[15:]
    assert row.n_pairs==120 and row.n_adjusted==105
    assert row.paired_raw_ic==pytest.approx(paired.value.corr(paired.gross_return,method="spearman"))
    assert row.raw_status==row.adjusted_status=="ok"


def test_style_dof_is_reported_and_too_small_dof_does_not_publish_adjusted_ic():
    source=controlled_frame(60)
    source["industry"]=[f"industry-{i}" for i in range(45)]+["industry-0"]*15
    row=diagnose_frame(source,"dof").iloc[0]
    assert row.raw_status=="ok" and row.n_adjusted==60
    assert row.residual_df<20 and row.adjusted_status=="insufficient_residual_df"
    assert np.isnan(row.ic_adjusted) and np.isfinite(row.paired_raw_ic)


def test_signal_fully_explained_by_industry_is_undefined_after_residualization():
    source=frame();source["industry"]=np.repeat(["A","B"],50)
    source["value"]=np.repeat([0.,1.],50)
    source["total_market_cap"]=100.
    row=diagnose_frame(source,"industry").iloc[0]
    assert row.adjusted_status=="constant_residual"
    assert np.isnan(row.ic_adjusted)
    assert row.adjusted_rank==2 and row.residual_df==98


def test_constant_market_cap_does_not_create_nan_standardized_control():
    source=frame();source["industry"]="A";source["total_market_cap"]=100.
    row=diagnose_frame(source,"constant-cap").iloc[0]
    assert row.ic_adjusted==pytest.approx(1.) and row.adjusted_rank==1


def test_future_date_changes_do_not_change_past_diagnostics():
    source=pd.concat([controlled_frame(),controlled_frame().assign(forecast_date=pd.Timestamp("2020-02-03"))],ignore_index=True)
    before=diagnose_frame(source,"time")
    source.loc[source.forecast_date.eq("2020-02-03"),"gross_return"]*=-1000
    after=diagnose_frame(source,"time")
    pd.testing.assert_series_equal(before.iloc[0],after.iloc[0])


def bootstrap_oracle(values,block,replications,seed):
    rng=np.random.default_rng(seed);means=[]
    for _ in range(replications):
        starts=rng.integers(0,len(values),size=math.ceil(len(values)/block))
        sampled=[values[(int(start)+offset)%len(values)] for start in starts for offset in range(block)]
        means.append(np.mean(sampled[:len(values)]))
    mean=np.mean(values)
    p=(1+sum(abs(value-mean)>=abs(mean) for value in means))/(replications+1)
    return np.quantile(means,[.025,.975]),p


def test_circular_bootstrap_matches_registered_centered_null_and_uncentered_ci():
    values=np.array([.1,-.05,.02,.03,.11,-.04,.08,-.09,.03,.04,.01,-.02])
    expected_ci,expected_p=bootstrap_oracle(values,3,100,20261116)
    result=summarize_ic(pd.Series(values),block=3,replications=100,seed=20261116)
    assert result["mean_ic"]==pytest.approx(values.mean())
    assert result["ci95"]==pytest.approx(expected_ci)
    assert result["p_value"]==pytest.approx(expected_p)
    assert result["multiplicity_adjusted"] is False


def test_summary_is_equal_weight_per_date_and_reproducible():
    values=pd.Series([.1,-.2,.3,.05,.04,-.1,.2,-.05,.1,.2,-.1,.15])
    first=summarize_ic(values,replications=100)
    assert first==summarize_ic(values,replications=100)
    assert first["mean_ic"]==pytest.approx(values.mean())
    assert first["n_dates"]==first["n_finite"]==len(values)


def test_missing_ic_dates_are_retained_in_time_blocks_not_compressed():
    values=pd.Series([.1,np.nan,.05,.02,-.04,.03,np.nan,-.01,.02,.07,-.03,.04])
    result=summarize_ic(values,replications=100)
    assert result["n_dates"]==12 and result["n_finite"]==10 and result["n_missing"]==2
    assert result["mean_ic"]==pytest.approx(values.mean())
    assert result!=summarize_ic(values.dropna(),replications=100)


def test_nullable_missing_ic_values_keep_their_date_positions():
    values=pd.Series([.1,pd.NA,.05,.02,-.04,.03,pd.NA,-.01,.02,.07,-.03,.04],dtype="Float64")
    result=summarize_ic(values,replications=100)
    assert result["n_dates"]==12 and result["n_missing"]==2
    assert result["mean_ic"]==pytest.approx(float(values.mean()))


def test_return_series_cannot_be_mislabeled_as_ic_outside_correlation_range():
    with pytest.raises(ValueError,match="range"):
        summarize_ic(pd.Series([1.2]*12))


@pytest.mark.parametrize("values",[[],[np.nan]*12,[.1]*12,[.1,.2]])
def test_unidentified_inference_does_not_invent_a_significant_p_value(values):
    result=summarize_ic(pd.Series(values,dtype=float),replications=100)
    assert result["p_value"] is None and result["warnings"]
    if len(values)==12 and values[0]==.1:
        assert result["mean_ic"]==pytest.approx(.1)


def test_block_sensitivity_is_explicit_and_not_selected_inside_summary():
    values=pd.Series(np.random.default_rng(6).normal(.01,.1,36))
    short=summarize_ic(values,block=3,replications=100)
    long=summarize_ic(values,block=6,replications=100)
    assert short["block_observations"]==3 and long["block_observations"]==6
    assert short["mean_ic"]==long["mean_ic"]


@pytest.mark.parametrize("changes",[dict(block=0),dict(block=True),dict(replications=0),dict(seed=-1)])
def test_invalid_bootstrap_settings_are_rejected(changes):
    with pytest.raises(ValueError):
        summarize_ic(pd.Series(np.arange(12)/100),**changes)


def test_duplicate_or_unsorted_date_index_is_not_a_valid_time_series():
    values=pd.Series(np.arange(12)/100,index=pd.to_datetime(["2020-01-02"]*12))
    with pytest.raises(ValueError,match="index"):
        summarize_ic(values)
