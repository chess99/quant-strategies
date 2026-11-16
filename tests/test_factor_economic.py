"""新两表的季度、修订和时点合同；不读取新因子或策略收益。"""

from copy import deepcopy

import numpy as np
import pandas as pd
import pytest

from quant_research.factors.economic import build_economic_snapshots, compute_economic_factors

S='SH600519'
TZ='Asia/Shanghai'


def record(period,ann,value,*,table='balancesheet',**changes):
    row=dict(ts_code='600519.SH',end_date=period,ann_date=ann,f_ann_date=ann,
        report_type='1',comp_type='1',source_ref='https://example.org/'+table+'/'+period)
    row['total_assets' if table=='balancesheet' else 'n_cashflow_act']=value
    row.update(changes);return row


def inputs(days=('2020-04-30',)):
    b=[record('20190331','20190425',800),record('20191231','20200320',1000),record('20200331','20200425',1200)]
    c=[record('20190331','20190425',-20,table='cashflow'),record('20191231','20200320',80,table='cashflow'),
       record('20200331','20200425',30,table='cashflow')]
    rows=[]
    for day in days:
        r=dict(symbol=S,observation_date=day,known_disclosed_period='2020-03-31')
        for field,value in [('net_income_ttm',131.),('gross_profit_ttm',340.),('total_market_cap',2000.)]:
            r[field]=value;r[field+'__status']='ok'
            r[field+'__available_at']=day+' 16:00:00+08:00' if field=='total_market_cap' else '2020-04-25 23:59:59.999999999+08:00'
        rows.append(r)
    return b,c,pd.DataFrame(rows)


def cell(out,name,day='2020-04-30',kind='values'):
    return getattr(out,kind).loc[(S,pd.Timestamp(day)),name]


def build(b,c,i,days=('2020-04-30',),**kwargs):
    return build_economic_snapshots(b,c,days,[S],income_snapshots=i,**kwargs)


def test_assets_are_levels_cashflows_are_cumulative_ttm_and_four_formulas_use_declared_denominators():
    b,c,i=inputs();out=build(b,c,i)
    for field,value in dict(total_assets=1200,total_assets_lag4q=800,average_total_assets=1000,
        operating_cashflow_ttm=130,net_income_minus_cashflow_ttm=1).items():
        assert cell(out,field)==value and cell(out,field,kind='status')=='ok'
    f=compute_economic_factors(out,S)
    assert f.values.iloc[0].to_dict()==pytest.approx(dict(asset_growth_yoy=.5,
        gross_profit_to_assets=340/1200,cashflow_yield_ttm=.065,accruals_to_assets=.001))
    assert set(out.lineage.statement)=={'balancesheet','cashflow','income'}
    assert out.decision_at.iloc[0]==pd.Timestamp('2020-05-01',tz=TZ)


def test_current_assets_do_not_fall_back_to_older_year_when_disclosed_original_is_unrecoverable():
    b,c,i=inputs();b[-1]['f_ann_date']='20200502';out=build(b,c,i)
    assert cell(out,'total_assets',kind='status')=='unrecoverable_disclosed_period'
    assert np.isnan(cell(out,'total_assets'))
    f=compute_economic_factors(out,S)
    assert f.status.asset_growth_yoy.iloc[0]!='ok' and f.status.gross_profit_to_assets.iloc[0]!='ok'
    assert f.status.cashflow_yield_ttm.iloc[0]=='ok'


def test_original_type5_restores_only_after_its_date_and_explicit_revision_blocks_stale_original():
    days=['2020-04-27','2020-04-29','2020-05-04'];b,c,i=inputs(days)
    original=deepcopy(b[-1]);original['report_type']='5';b[-1].update(f_ann_date='20200502',total_assets=1250)
    notice=dict(statement='balancesheet',symbol=S,end_date='20200331',ann_date='20200428',
        fields=['total_assets'],source_ref='https://example.org/correction')
    out=build(b+[original],c,i,days,correction_notices=[notice])
    assert cell(out,'total_assets',days[0])==1200
    assert cell(out,'total_assets',days[1],kind='status')=='unrecoverable_disclosed_period'
    assert cell(out,'total_assets',days[2])==1250


def test_same_day_conflict_is_field_specific_and_type4_has_priority_without_missing_fallback():
    b,c,i=inputs();out=build(b+[dict(b[-1],report_type='5',total_assets=1199)],c,i)
    assert cell(out,'total_assets',kind='status')=='conflicting_versions'
    assert cell(out,'operating_cashflow_ttm')==130
    out=build(b+[dict(b[-1],report_type='4',total_assets=None)],c,i)
    assert cell(out,'total_assets',kind='status')=='missing_field'


def test_later_restored_original_cannot_replace_already_known_adjustment():
    b,c,i=inputs();b += [dict(b[-1],ann_date='20200427',f_ann_date='20200427',report_type='4',total_assets=1250),
                       dict(b[-1],ann_date='20200429',f_ann_date='20200429',report_type='5',total_assets=1200)]
    out=build(b,c,i);assert cell(out,'total_assets')==1250


def test_old_asset_revision_updates_only_dependent_factors_and_their_availability():
    b,c,i=inputs();b.append(record('20190331','20200429',900,report_type='4'));out=build(b,c,i)
    f=compute_economic_factors(out,S)
    assert f.values.asset_growth_yoy.iloc[0]==pytest.approx(1/3)
    assert f.values.accruals_to_assets.iloc[0]==pytest.approx(1/1050)
    assert cell(out,'average_total_assets',kind='available_at')==pd.Timestamp('2020-04-29 23:59:59.999999999',tz=TZ)
    assert cell(out,'total_assets',kind='available_at')==pd.Timestamp('2020-04-25 23:59:59.999999999',tz=TZ)
    assert f.available_at.gross_profit_to_assets.iloc[0]==pd.Timestamp('2020-04-25 23:59:59.999999999',tz=TZ)


def test_newer_formal_period_in_one_statement_does_not_allow_mixed_quarter_ratios():
    days=['2020-08-21'];b,c,i=inputs(days)
    b += [record('20190630','20190820',1000),record('20200630','20200820',1400)]
    out=build(b,c,i,days);assert cell(out,'total_assets',days[0])==1400
    assert cell(out,'gross_profit_ttm',days[0],kind='status')=='inconsistent_report_periods'
    assert cell(out,'operating_cashflow_ttm',days[0],kind='status')=='unrecoverable_disclosed_period'
    f=compute_economic_factors(out,S)
    assert f.status.asset_growth_yoy.iloc[0]=='ok' and f.status.cashflow_yield_ttm.iloc[0]!='ok'


def test_future_versions_cannot_change_earlier_values_or_visibility():
    b,c,i=inputs();before=build(b,c,i)
    b.append(record('20200630','20200820',1e12));c.append(record('20200331','20200502',1e12,table='cashflow',report_type='4'))
    after=build(b,c,i)
    for name in ('values','status','available_at','periods'):
        pd.testing.assert_frame_equal(getattr(before,name),getattr(after,name))


def test_missing_components_and_nonfinancial_scope_keep_the_full_requested_grid():
    b,c,i=inputs();out=build_economic_snapshots(b,c[:-1],['2020-04-30'],[S,'SZ000001'],income_snapshots=i)
    assert len(out.values)==2 and out.values.index.names==['symbol','observation_date']
    assert cell(out,'operating_cashflow_ttm',kind='status')=='unrecoverable_disclosed_period'
    b=[dict(r,comp_type='2') for r in b];out=build(b,c,i)
    assert cell(out,'total_assets',kind='status')=='unsupported_company_type'


def test_invalid_assets_and_late_income_components_block_only_their_dependencies():
    b,c,i=inputs();b[0]['total_assets']=0.;i['gross_profit_ttm__available_at']='2020-05-02 00:00:00+08:00'
    out=build(b,c,i);f=compute_economic_factors(out,S)
    assert f.status.asset_growth_yoy.iloc[0]!='ok' and f.status.accruals_to_assets.iloc[0]!='ok'
    assert f.status.gross_profit_to_assets.iloc[0]=='not_available'
    assert f.status.cashflow_yield_ttm.iloc[0]=='ok'


def test_missing_dates_cannot_create_guessed_publication_and_correction_notices_cannot_carry_money():
    b,c,i=inputs();b[-1]['ann_date']=None
    with pytest.raises(ValueError,match='timing'):build(b,c,i)
    b,c,i=inputs();notice=dict(statement='balancesheet',symbol=S,end_date='20200331',ann_date='20200428',
        fields=['total_assets'],source_ref='https://example.org/correction',total_assets=999)
    with pytest.raises(ValueError,match='timing-only'):build(b,c,i,correction_notices=[notice])


def test_conflicting_security_identities_cannot_hide_a_correction_or_attach_income_to_another_issuer():
    b,c,i=inputs()
    notice=dict(statement='balancesheet',symbol='SZ000001',ts_code='600519.SH',end_date='20200331',
        ann_date='20200428',fields=['total_assets'],source_ref='https://example.org/correction')
    with pytest.raises(ValueError,match='identities'):build(b,c,i,correction_notices=[notice])
    i['ts_code']='000001.SZ'
    with pytest.raises(ValueError,match='identities'):build(b,c,i)
    b[-1]['symbol']='SZ000001'
    with pytest.raises(ValueError,match='identities'):build(b,c,inputs()[2])


def test_income_observation_requires_date_only_keys_and_provenance_is_retained():
    b,c,i=inputs();i['observation_date']='2020-04-30 09:30:00'
    with pytest.raises(ValueError,match='date-only'):build(b,c,i)
    b,c,i=inputs();i['source_ref']='accepted-initial-panel-income-snapshot'
    out=build(b,c,i);trace=out.lineage.query("statement == 'income'")
    assert all(tuple(x)==('accepted-initial-panel-income-snapshot',) for x in trace.source_refs)
    assert all(len(x)==1 for x in trace.source_row_ids)


def test_unrecovered_prior_ttm_component_keeps_its_disclosure_notice_and_no_future_recovery_date():
    b,c,i=inputs();c[1]['f_ann_date']='20200502';out=build(b,c,i)
    assert cell(out,'operating_cashflow_ttm',kind='status')=='unrecoverable_disclosed_period'
    row=out.lineage.query("statement == 'cashflow' and component == 'prior_annual'").iloc[0]
    assert row.selected_public_date==pd.Timestamp('2020-03-20')
    assert row.selected_report_type=='timing-only'
    assert row.source_refs and row.source_row_ids
    assert '2020-05-02' not in str(row.to_dict())


def test_new_same_period_disclosure_blocks_old_body_until_the_new_amount_is_visible():
    b,c,i=inputs();b.append(record('20200331','20200429',1300,f_ann_date='20200502'))
    out=build(b,c,i)
    assert cell(out,'total_assets',kind='status')=='unrecoverable_disclosed_period'
    assert np.isnan(cell(out,'total_assets'))


def test_formula_stage_also_rejects_ok_values_with_missing_or_future_visibility():
    b,c,i=inputs();out=build(b,c,i)
    out.available_at.loc[(S,pd.Timestamp('2020-04-30')),'total_assets']=pd.Timestamp('2020-05-02',tz=TZ)
    f=compute_economic_factors(out,S)
    assert f.status.gross_profit_to_assets.iloc[0]=='not_available' and np.isnan(f.values.gross_profit_to_assets.iloc[0])


def test_optional_empty_actual_date_uses_supplied_announcement_and_nonstandard_report_is_not_coerced():
    b,c,i=inputs();b[-1]['f_ann_date']='';b.append(record('20200415','20200428',99999))
    out=build(b,c,i)
    assert cell(out,'total_assets')==1200
    assert len(out.audit['balancesheet']['out_of_scope_records'])==1
    assert out.for_symbol(S).decision_at.iloc[0]==pd.Timestamp('2020-05-01',tz=TZ)


def test_correction_id_is_explicit_or_safely_content_derived_and_never_ambiguous():
    b,c,i=inputs();notice=dict(statement='balancesheet',symbol=S,end_date='20200331',ann_date='20200428',
        fields=['total_assets'],source_ref='https://example.org/correction',source_row_id=None)
    out=build(b,c,i,correction_notices=[notice]);row=out.lineage.query("statement == 'balancesheet' and component == 'current'").iloc[0]
    assert all(isinstance(x,str) for x in row.source_row_ids)
    with pytest.raises(ValueError,match='identity'):build(b,c,i,correction_notices=[dict(notice,source_row_id='')])


@pytest.mark.parametrize('missing',[None,'',pd.NA,np.nan])
def test_nullable_actual_publication_keeps_the_declared_announcement_without_boolean_ambiguity(missing):
    b,c,i=inputs();b[-1]['f_ann_date']=missing;i['ts_code']=None
    assert cell(build(b,c,i),'total_assets')==1200


def test_missing_market_cap_and_missing_financial_metadata_have_distinct_reasons():
    b,c,i=inputs();out=build(b,c,pd.DataFrame())
    assert cell(out,'total_market_cap',kind='status')=='missing_market_cap'
    assert compute_economic_factors(out,S).status.cashflow_yield_ttm.iloc[0]=='missing_market_cap'
    i=i.drop(columns='gross_profit_ttm__status');out=build(b,c,i)
    assert cell(out,'gross_profit_ttm',kind='status')=='missing_financial_metadata'
