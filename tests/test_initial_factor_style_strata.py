import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest


SOURCE = Path(__file__).parents[1] / 'studies/factor-research/diagnose_initial_style_strata.py'
spec = importlib.util.spec_from_file_location('initial_style_strata', SOURCE)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def features(values, eligible=None):
    n = len(values)
    return pd.DataFrame(dict(symbol=[f'S{i}' for i in range(n)],
        forecast_date=pd.Timestamp('2018-01-05'), factor_id='f', value=values,
        feature_eligible=[True] * n if eligible is None else eligible,
        feature_status='ok', available_at=pd.Timestamp('2018-01-05 16:00', tz='Asia/Shanghai'),
        decision_at=pd.Timestamp('2018-01-06', tz='Asia/Shanghai')))


def context(n=6):
    return pd.DataFrame(dict(symbol=[f'S{i}' for i in range(n)],
        forecast_date=pd.Timestamp('2018-01-05'), cohort_eligible=True,
        common16_feature_eligible=[i % 2 == 0 for i in range(n)],
        industry=['I1'] * (n // 2) + ['I2'] * (n - n // 2),
        total_market_cap=np.arange(1, n+1, dtype=float)))


def test_x_defined_bins_preserve_ties_missing_and_precommon_scope():
    c = context()
    c['total_market_cap'] = [1, 1, 1, 4, 5, -1]
    a = features([10, 10, 10, 40, 50, np.nan]).assign(factor_id='amount_level_20')
    a.loc[5, 'feature_eligible'] = False
    strata = module.make_strata(c, a)
    size = strata.loc[strata.partition.eq('size')].set_index('symbol').stratum
    assert size.loc['S0'] == size.loc['S1'] == size.loc['S2']
    assert size.loc['S5'] == 'unknown'
    amount = strata.loc[strata.partition.eq('amount20')].set_index('symbol').stratum
    assert amount.loc['S5'] == 'unknown'
    # S1/S3/S5 fail common16 but still establish the same pre-label cutoffs.
    changed = c.assign(common16_feature_eligible=True)
    pd.testing.assert_frame_equal(strata, module.make_strata(changed, a))


def test_missing_industry_is_explicit_unknown():
    c = context(); c.loc[0, 'industry'] = 'UNKNOWN'; c.loc[1, 'industry'] = None
    a = features(np.arange(6)).assign(factor_id='amount_level_20')
    rows = module.make_strata(c, a).query("partition == 'industry'")
    assert rows.loc[rows.symbol.isin(['S0', 'S1']), 'stratum'].eq('unknown').all()


def test_future_feature_marked_eligible_is_rejected():
    f = features([1, 2])
    f.loc[1, 'available_at'] = pd.Timestamp('2018-01-07', tz='Asia/Shanghai')
    with pytest.raises(ValueError, match='eligibility'):
        module.accepted_values(f)


def test_strata_keep_empty_requested_groups_and_undefined_ic():
    f = features([1, 2, 3, 4, 5, 6])
    c = context()
    s = module.make_strata(c, f.assign(factor_id='amount_level_20'))
    y = c[['symbol', 'forecast_date']].assign(gross_return=np.arange(6), status='ok', matured=True)
    daily, _ = module.diagnose(f, c, y, s, factor_ids=['f'], min_pairs=50)
    assert set(daily.cohort) == {'own', 'common16'}
    unknown = daily.loc[daily.stratum.eq('unknown')]
    assert not unknown.empty and unknown.n_requested.eq(0).all()
    assert daily.ic.isna().all()
    assert daily.status.eq('insufficient_pairs').all()
    assert daily.groupby(['cohort', 'partition']).n_requested.sum().to_dict() == {
        ('own','amount20'):6,('own','industry'):6,('own','size'):6,
        ('common16','amount20'):3,('common16','industry'):3,('common16','size'):3}


def test_raw_groups_keep_ties_and_missing_returns_out_of_denominator():
    r = pd.DataFrame(dict(value=[1,1,1,1,1,2], feature_eligible=True,
        gross_return=[0,1,2,3,np.nan,5], status='ok', matured=True))
    result = module.raw_stats(r, min_pairs=2)
    assert result['n_pairs'] == 5
    assert result['q1_n'] == 0  # four tied low ranks remain in the middle group.
    assert np.isnan(result['q1_mean'])
    assert np.isnan(result['q5_minus_q1'])
    assert result['q5_n'] == 1


def test_x_exposure_ignores_y_and_constant_is_undefined():
    f = features([1,2,3,4,5,6]); c = context()
    c['amount20_value'] = np.arange(1,7)
    result = module.x_exposure(f.merge(c, on=['symbol','forecast_date']))
    assert result['size_rank_corr'] == pytest.approx(1)
    assert result['amount20_rank_corr'] == pytest.approx(1)
    assert result['industry_n'] == 6 and result['industry_categories'] == 2
    assert 0 < result['industry_r2'] < 1
    f['value'] = 3
    result = module.x_exposure(f.merge(c, on=['symbol','forecast_date']))
    assert np.isnan(result['size_rank_corr']) and np.isnan(result['industry_r2'])
    assert result['industry_status'] == 'constant_signal'


def test_label_reader_returns_only_mature_training_values_and_keeps_metadata(tmp_path):
    day = pd.to_datetime(['2018-01-05', '2020-12-30', '2023-01-05', '2018-01-05', '2020-12-15'])
    ends = pd.to_datetime(['2018-02-05T01:30:00Z', '2021-01-15T01:30:00Z',
                           '2023-02-05T01:30:00Z', '2018-01-15T01:30:00Z',
                           '2020-12-31T16:00:00Z'])
    f = pd.DataFrame(dict(symbol=['S1','S2','S3','S4','S5'],forecast_date=day,
        decision_at=day.tz_localize('Asia/Shanghai') + pd.Timedelta(days=1),
        horizon=[20,20,20,5,20],label_end=ends,matured=True,status='ok',
        gross_return=[.1,999.,-999.,888.,777.]))
    path = tmp_path/'labels.parquet';pq.write_table(pa.Table.from_pandas(f),path)
    y = module.read_training_labels(path)
    assert list(y.symbol) == ['S1','S2','S5']
    assert y.loc[y.symbol.eq('S1'),'gross_return'].iloc[0] == .1
    assert y.loc[y.symbol.eq('S2'),'gross_return'].isna().all()
    assert y.loc[y.symbol.eq('S2'),'status'].eq('not_matured').all()
    assert not y.loc[y.symbol.eq('S2'),'matured'].any()
    # Exactly midnight Shanghai at cutoff is excluded as well.
    assert y.loc[y.symbol.eq('S5'),'gross_return'].isna().all()
    assert y.loc[y.symbol.eq('S5'),'status'].eq('not_matured').all()


def test_stratum_definition_cannot_use_duplicate_context_rows():
    c = pd.concat([context(),context().iloc[:1]],ignore_index=True)
    with pytest.raises(ValueError, match='duplicate'):
        module.make_strata(c, features(np.arange(6)).assign(factor_id='amount_level_20'))
