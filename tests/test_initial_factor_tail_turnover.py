from fractions import Fraction
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest


SPEC=importlib.util.spec_from_file_location('initial_tail_turnover',
    Path(__file__).parents[1]/'studies/factor-research/diagnose_initial_tail_turnover.py')
M=importlib.util.module_from_spec(SPEC);SPEC.loader.exec_module(M)


def snap(values,tail='Q5',base=None,visible=None,present=True):
    values=pd.Series(values,dtype=float)
    base=set(values.index) if base is None else set(base)
    visible=set(values.index) if visible is None else set(visible)
    return M.tail_snapshot(values,base,visible,tail,observation_present=present)


def test_average_rank_ties_are_not_split_and_empty_tail_is_undefined():
    values={str(i):0 for i in range(9)};values['9']=1
    low=snap(values,'Q1');high=snap(values,'Q5')
    assert low['status']=='empty_tail' and low['weights'] is None
    assert high['weights']=={'9':Fraction(1)}
    assert snap(dict(a=1,b=1,c=1))['status']=='constant_signal'


def test_known_rotation_has_half_l1_entry_exit_and_overlap():
    old=snap(dict(zip('abcdef',range(6))))
    new=snap(dict(zip('abcfde',range(6))))
    result=M.transition(old,new,'Q5')
    assert result['half_l1']==.5
    assert (result['entries'],result['exits'],result['overlap'])==(1,1,1)
    assert result['half_l1_pool_boundary']==0 and result['half_l1_eligibility_boundary']==0
    assert result['half_l1_common_visible']==.5 and result['common_restricted_half_l1']==.5


def test_pool_boundary_and_common_reranking_are_distinct():
    values=dict(zip('abcdefg',range(7)))
    old=snap(values,base=set('abcdef'));new=snap(values,base=set('abcdeg'))
    result=M.transition(old,new,'Q5')
    assert result['half_l1']==.5 and result['half_l1_pool_boundary']==.5
    assert result['half_l1_eligibility_boundary']==0 and result['common_restricted_half_l1']==0


def test_feature_eligibility_drift_is_not_pool_drift_or_common_reranking():
    values=dict(zip('abcdefg',range(7)))
    old=snap(values,visible=set('abcdef'));new=snap(values,visible=set('abcdeg'))
    result=M.transition(old,new,'Q5')
    assert result['half_l1']==.5 and result['half_l1_eligibility_boundary']==.5
    assert result['half_l1_pool_boundary']==0 and result['common_restricted_half_l1']==0


def test_equal_weight_renormalization_on_common_symbols_is_not_pure_reranking():
    values={str(i):i for i in range(11)}
    old=snap(values,base={str(i) for i in range(10)});new=snap(values)
    result=M.transition(old,new,'Q5')
    assert Fraction(result['half_l1_exact'])==Fraction(1,3)
    assert Fraction(result['half_l1_pool_boundary_exact'])==Fraction(1,6)
    assert Fraction(result['half_l1_common_visible_exact'])==Fraction(1,6)
    assert result['common_restricted_half_l1']==0
    assert sum(Fraction(result[k+'_exact']) for k in ['half_l1_pool_boundary',
        'half_l1_eligibility_boundary','half_l1_common_visible'])==Fraction(result['half_l1_exact'])


def test_disjoint_valid_pools_have_full_target_change_but_no_common_reordering_estimate():
    old=snap(dict(zip('abcdef',range(6))));new=snap(dict(zip('uvwxyz',range(6))))
    result=M.transition(old,new,'Q5')
    assert result['half_l1']==1 and result['half_l1_pool_boundary']==1
    assert result['entries']==result['exits']==2 and result['overlap']==0
    assert result['n_common_visible']==0 and result['common_restricted_half_l1'] is None
    assert result['common_restricted_status']=='previous_insufficient_visible'


@pytest.mark.parametrize('bad',[None,snap(dict(a=1,b=1)),snap({},present=False),snap(dict(a=1,b=2),'Q1')])
def test_first_constant_missing_and_empty_are_not_cash_liquidations(bad):
    result=M.transition(bad,snap(dict(zip('abcdef',range(6)))),'Q5')
    assert result['half_l1'] is None and result['entries'] is None and result['exits'] is None
    assert result['status']!='ok'


def fixture(days):
    rows=[];context=[]
    for day in days:
        for n,symbol in enumerate('abcdef'):
            context.append(dict(forecast_date=day,symbol=symbol,cohort_eligible=True,
                ordinary_a_share=True,historical_member=True,common16_feature_eligible=True))
            for factor in ['f','g']:
                rows.append(dict(forecast_date=day,symbol=symbol,factor_id=factor,value=float(n),
                    feature_status='ok',feature_eligible=True,
                    available_at=day.tz_localize('Asia/Shanghai')+pd.Timedelta(hours=16),
                    decision_at=day.tz_localize('Asia/Shanghai')+pd.Timedelta(days=1)))
    return pd.DataFrame(rows),pd.DataFrame(context)


def test_missing_registered_observation_is_kept_and_not_bridged():
    days=pd.to_datetime(['2018-01-05','2018-02-02','2018-03-09'])
    f,c=fixture(days[[0,2]])
    snapshots,turns=M.analyze(f,c,['f','g'],days)
    rows=turns.loc[turns.cohort.eq('own')&turns.factor_id.eq('f')&turns['tail'].eq('Q5')]
    assert len(rows)==3 and rows.half_l1.isna().all()
    assert rows.status.tolist()==['first_observation','current_observation_missing','previous_observation_missing']
    assert len(snapshots)==3*2*2*2


def test_peer_eligibility_changes_common16_without_changing_own_tail():
    days=pd.to_datetime(['2018-01-05','2018-02-02']);f,c=fixture(days)
    bad=f.forecast_date.eq(days[1])&f.symbol.eq('f')&f.factor_id.eq('g')
    f.loc[bad,['feature_status','feature_eligible']]=['missing_input',False];f.loc[bad,'value']=np.nan
    c.loc[c.forecast_date.eq(days[1])&c.symbol.eq('f'),'common16_feature_eligible']=False
    _,turns=M.analyze(f,c,['f','g'],days)
    selected=turns.loc[turns.forecast_date.eq(days[1])&turns.factor_id.eq('f')&turns['tail'].eq('Q5')].set_index('cohort')
    assert selected.loc['own','half_l1']==0
    assert selected.loc['common16','half_l1_eligibility_boundary']>0


def test_future_visibility_and_label_columns_are_rejected():
    f,c=fixture(pd.to_datetime(['2018-01-05']))
    f.loc[0,'available_at']=pd.Timestamp('2018-01-07',tz='Asia/Shanghai')
    with pytest.raises(ValueError,match='eligibility'):
        M.analyze(f,c,['f','g'],pd.to_datetime(['2018-01-05']))
    f,c=fixture(pd.to_datetime(['2018-01-05']));f['gross_return']=999
    with pytest.raises(ValueError,match='X only'):
        M.analyze(f,c,['f','g'],pd.to_datetime(['2018-01-05']))


def test_reader_will_not_open_a_labels_artifact(tmp_path):
    with pytest.raises(ValueError,match='X artifact'):
        M.read_training_x(tmp_path,dict(path='labels.parquet'),'labels')
